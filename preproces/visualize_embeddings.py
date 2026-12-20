"""Inspect adjacent V-JEPA clips, using the last temporal token of each clip."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoVideoProcessor
from src.embedding import prepare_rgb

DEFAULT = '/data/ycg/ucr_work/egodex_embeddings/part1/add_remove_lid/0.pt'


def compare(z):
    # Each endpoint token has context from the whole clip, never the next clip.
    x = torch.nn.functional.normalize(z[:, -1].float().flatten(1, 2), dim=-1)
    scores = (x[:-1] @ x[1:].transpose(1, 2)).numpy()
    change = (1 - scores.diagonal(axis1=1, axis2=2)).clip(0, 2)
    n = z.size(2)
    xy = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2)
    dst = scores.argmax(-1)
    back = np.take_along_axis(scores.argmax(1), dst, axis=1)
    delta = xy[dst] - xy
    dist = np.linalg.norm(delta, axis=-1)
    mutual = back == np.arange(len(xy))
    # Discard stationary matches, very long jumps and weak similarities.
    valid = mutual & (dist > 0) & (dist <= 5) & (scores.max(-1) >= .5)
    return change.reshape(-1, n, n), xy, delta, valid, scores.max(-1)


def read_frames(r):
    proc = AutoVideoProcessor.from_pretrained(r['checkpoint'], local_files_only=True)
    cap = cv2.VideoCapture(r['video'])
    frames = []
    try:
        for end in r['end_frame'].tolist():
            for _ in range(r['clip_size']):
                if not cap.grab():
                    raise IOError('Truncated video')
            ok, bgr = cap.retrieve()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != end + 1:
                raise ValueError('Frame mismatch')
            rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pixels = prepare_rgb(rgb[None], proc)[0, 0].permute(1, 2, 0)
            rgb = pixels * torch.tensor(proc.image_std) + torch.tensor(proc.image_mean)
            frames.append(Image.fromarray(rgb.mul(255).round().clamp(0,255).byte().numpy()))
    finally:
        cap.release()
    return frames


BG, INK, SUB, CYAN = '#0c1624', '#f2f6fa', '#a9bfd2', '#51f6df'
S, GAP, M = 384, 18, 28
W = 2*M + 3*S + 2*GAP
XS = [M + j*(S+GAP) for j in range(3)]


def label(draw, pos, text, size=17, color=INK, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    draw.text(pos, text, font=ImageFont.truetype(name, size), fill=color)


def palette(v):
    return cv2.applyColorMap(np.uint8(255*np.clip(v,0,1)), cv2.COLORMAP_INFERNO)[:,:,::-1].copy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', nargs='?', type=Path, default=Path(DEFAULT))
    p.add_argument('--out', type=Path, default=Path('visualizations'))
    a = p.parse_args()
    torch.set_num_threads(4)
    r = torch.load(a.cache, map_location='cpu', weights_only=True)
    ends = r['end_frame'].numpy()
    z = r['z']
    assert len(ends) == len(z) >= 2 and z.shape[2] == z.shape[3] == 16
    assert np.array_equal(ends+1, np.arange(1,len(z)+1)*r['clip_size'])
    frames = read_frames(r)
    d, xy, delta, valid, conf = compare(z)
    low, high = np.percentile(d, [2, 98])
    task = a.cache.parent.name
    folder = a.out / a.cache.parent.parent.name / task / a.cache.stem
    folder.mkdir(parents=True, exist_ok=True)
    # Require support from nearby patches moving to similar offsets.
    shown = np.zeros_like(valid)
    for i, mask in enumerate(valid):
        ids = np.flatnonzero(mask)
        loc = xy[ids]
        motion = delta[i, ids]
        nearby = np.linalg.norm(loc[:,None]-loc[None,:], axis=2) <= 2.5
        aligned = np.linalg.norm(motion[:,None]-motion[None,:], axis=2) <= 1.1
        support = (nearby & aligned).sum(1)
        for k in np.argsort(-(support + conf[i,ids])):
            if support[k] < 3 or shown[i].sum() == 24:
                break
            if np.all(np.linalg.norm(xy[shown[i]]-loc[k], axis=1) >= 2):
                shown[i,ids[k]] = True
    np.savez_compressed(folder/'matches.npz', change=d, xy=xy, delta=delta, valid=valid,
                        displayed=shown, similarity=conf, frames=ends, scale=[low,high])
    counts = shown.sum(1)
    print('Matches per pair', counts, 'heat range', low, high, flush=True)

    def render(i):
        out = Image.new('RGB', (W, 568), BG)
        draw = ImageDraw.Draw(out)
        label(draw, (M, 15), 'V-JEPA 2   /   ' + task.replace('_',' ').title(), 25, INK, True)
        label(draw, (W-334, 23), f'EgoDex    /    {a.cache.stem}      +{r["clip_size"]/r["fps"]:.3f} s      {i+1:02d} / {len(d)}', 16, CYAN)
        draw.line((M,61,W-M,61), '#2b4054', 1)
        for x, title in zip(XS, ['01   RGB input', '02   Feature change', '03   Patch matches']):
            label(draw, (x,75), title, 20, INK, True)
        image = frames[i].resize((S,S))
        out.paste(image, (XS[0],114))
        heat = Image.fromarray(palette((d[i]-low)/max(high-low,1e-6))).resize((S,S),Image.Resampling.NEAREST)
        out.paste(Image.blend(image,heat,.68), (XS[1],114))
        dest = frames[i+1].resize((S,S))
        out.paste(Image.blend(dest,Image.new('RGB',dest.size,BG),.24), (XS[2],114))
        for j in np.flatnonzero(shown[i]):
            u = np.array([XS[2],114]) + (xy[j]+.5)*S/16
            v = u + delta[i,j]*S/16
            e = (v-u)/np.linalg.norm(v-u)
            side = np.array([-e[1], e[0]])*5
            head = [tuple(v),tuple(v-11*e+side),tuple(v-11*e-side)]
            for color, width in [(BG,5),(CYAN,2)]:
                draw.line([tuple(u),tuple(v)],color,width)
                draw.polygon(head,fill=color,outline=BG)
            draw.ellipse((*tuple(u-3),*tuple(u+3)),INK,outline=BG)
        for col, k in [(0,i),(2,i+1)]:
            desc = f'Frame {ends[k]:03d}   /   {ends[k]/r["fps"]:.2f} s'
            if col == 2:
                desc += f'     {counts[i]} arrows'
            label(draw,(XS[col],510),desc,17)
        label(draw,(M,536),'Center crop   /   clip endpoint',14,SUB)
        label(draw,(XS[2],536),'Local agreement   /   camera motion included',14,SUB)
        bar = Image.fromarray(palette(np.linspace(0,1,212)[None,:])).resize((212,12))
        out.paste(bar,(XS[1]+76,517))
        label(draw,(XS[1],510),f'{low:.3f}',16)
        label(draw,(XS[1]+301,510),f'{high:.3f}',16)
        label(draw,(XS[1],536),'1 - cosine similarity    /    episode P02 to P98',14,SUB)
        return out

    picks = [int(g[np.argmax(counts[g])]) for g in np.array_split(np.arange(len(d)),min(3,len(d)))]
    board = Image.new('RGB',(W,568*len(picks)),BG)
    for j,i in enumerate(picks):
        board.paste(render(i),(0,568*j))
    board.save(folder/'overview.png')
    render(int(counts.argmax())).save(folder/'peak.png')
    seq = [render(i).resize((933,426)).quantize(256) for i in range(len(d))]
    seq[0].save(folder/'sequence.gif',save_all=True,append_images=seq[1:],duration=530,loop=0, optimize=False)
    with Image.open(folder/'sequence.gif') as gif:
        assert gif.n_frames == len(d)
    print('PASS',folder,'pairs',len(d),'overview source frames',ends[picks])


if __name__ == '__main__':
    main()
