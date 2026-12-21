"""RGB-only EgoDex motion pilot. Run from project root with python -m preproces.motion_pilot."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoVideoProcessor, VJEPA2Model

ROOT = Path("/data/ycg/ucr_work")
TASKS = ("add_remove_lid", "build_unstack_lego", "clean_surface", "flip_pages",
         "arrange_topple_dominoes", "crumple_flatten_paper", "charge_uncharge_device",
         "assemble_jenga", "fry_egg", "dry_hands")
N, PATCH, CLIP = 16, 16, 8
XY = np.indices((N, N))[::-1].reshape(2, -1).T.copy()
NEAR = np.abs(XY[:, None] - XY[None, :]).max(-1)
METHODS = ("change", "magnitude", "strength", "coherence_score", "entropy_score",
           "cluster_score", "importance", "cluster_importance")


def choose(args):
    """One episode per task, in a fixed order. Never sample the test split."""
    if args.episodes:
        files = [args.part / p for p in args.episodes]
        if not 5 <= len(files) <= 10 or len(set(p.resolve() for p in files)) != len(files):
            raise ValueError("Supply 5-10 distinct task/id.mp4 paths")
        for p in files:
            if p.resolve().parent.parent != args.part.resolve() or not p.is_file() or p.suffix != ".mp4":
                raise ValueError(f"Expected a video under {args.part}: {p}")
        return files
    files = []
    tasks = list(dict.fromkeys([*TASKS, *sorted(p.name for p in args.part.iterdir() if p.is_dir())]))
    for name in tasks:
        for p in sorted((args.part / name).glob("*.mp4"), key=lambda x: (len(x.name), x.name)):
            cap = cv2.VideoCapture(str(p))
            enough = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 4 * CLIP
            cap.release()
            if enough:
                files.append(p)
                break
        if len(files) == args.count:
            return files
    raise ValueError(f"Only found {len(files)} tasks with at least 32 frames")


class Reader:
    def __init__(self, args):
        self.args = args
        self.proc = AutoVideoProcessor.from_pretrained(str(args.checkpoint), local_files_only=True)
        self.model = None

    @torch.inference_mode()
    def read(self, video):
        a = self.args
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            count = min(a.clips, total // CLIP)
            if not cap.isOpened() or fps <= 0 or count < 2:
                raise ValueError(f"Cannot read two clips from {video}")
            indexes = np.arange(count) * CLIP + CLIP - 1
            cache = a.cache / a.part.name / video.parent.name / (video.stem + ".pt")
            cached = cache.is_file() and not a.fresh
            if cached:
                r = torch.load(cache, map_location="cpu", weights_only=True)
                if (Path(r["video"]).resolve() != video.resolve() or r["clip_size"] != CLIP
                        or Path(r["checkpoint"]).resolve() != a.checkpoint.resolve()
                        or not np.array_equal(r["end_frame"][:count].numpy(), indexes)
                        or tuple(r["z"][:count].shape) != (count, 4, N, N, 1024)):
                    raise ValueError(f"Incompatible cache {cache}. Use --fresh to bypass.")
                z = r["z"][:count, -1].float().clone()
                del r
            else:
                if self.model is None:
                    model, info = VJEPA2Model.from_pretrained(
                        str(a.checkpoint), local_files_only=True, output_loading_info=True)
                    if info.get("missing_keys") or info.get("mismatched_keys"):
                        raise ValueError("Checkpoint is incomplete")
                    self.model = model.requires_grad_(False).eval().to(a.device)
                z = torch.empty(count, N, N, 1024)
            images = []
            for t in range(count):
                frames = []
                for j in range(CLIP):
                    if not cap.grab():
                        raise IOError(f"Missing frame {t*CLIP+j} in {video}")
                    if not cached or j == CLIP-1:
                        ok, bgr = cap.retrieve()
                        if not ok:
                            raise IOError(f"Failed to decode {video}")
                        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                rgb = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
                pixels = self.proc(rgb, return_tensors="pt", do_sample_frames=False).pixel_values_videos
                if pixels.shape != (1, len(frames), 3, 256, 256):
                    raise ValueError("Expected 256x256 model inputs")
                last = pixels[0, -1].permute(1, 2, 0)
                last = last * torch.tensor(self.proc.image_std) + torch.tensor(self.proc.image_mean)
                images.append(last.mul(255).round().clamp(0, 255).byte().numpy())
                if not cached:
                    y = self.model(pixel_values_videos=pixels.to(a.device), skip_predictor=True)
                    z[t] = y.last_hidden_state.reshape(4, N, N, 1024)[-1].half().float().cpu()
            if not torch.isfinite(z).all() or (z.norm(dim=-1) == 0).any():
                raise ValueError("Non-finite or zero patch embeddings")
            return torch.nn.functional.normalize(z.flatten(1, 2), dim=-1), images, indexes, fps, cached
        finally:
            cap.release()


def entropy(prob):
    return -(prob * np.log(prob.clip(1e-30))).sum(-1) / np.log(prob.shape[-1])


def clusters(residual, active, tolerance=1.1):
    """Connected components on the 8-neighbor grid with similar displacement."""
    similar = np.linalg.norm(residual[:, None] - residual[None, :], axis=-1) <= tolerance
    links = (NEAR == 1) & similar
    unseen = active.copy()
    labels = np.zeros(len(XY), np.int32)
    label = 0
    for root in np.flatnonzero(active):
        if not unseen[root]:
            continue
        group = [root]
        unseen[root] = False
        for j in group:
            neighbors = np.flatnonzero(links[j] & unseen)
            unseen[neighbors] = False
            group.extend(neighbors.tolist())
        if len(group) >= 3:
            label += 1
            labels[group] = label
    return labels


def measure(x, y, args):
    """Compare consecutive clips using L2-normalized patch embeddings."""
    scores = x @ y.T
    prob = (scores / args.tau).softmax(-1).numpy()
    s = scores.numpy()
    dst = s.argmax(1)
    raw = XY[dst] - XY
    magnitude = np.linalg.norm(raw, axis=1)
    confidence = s.max(1)
    # Each destination must also select its source as the best reverse match.
    valid = (s.argmax(0)[dst] == np.arange(len(XY))) & (confidence >= args.sim)
    valid &= magnitude <= args.max_jump  # include zero motion in the global estimate
    global_ok = valid.sum() >= 12
    shift = np.median(raw[valid], axis=0) if global_ok else np.zeros(2)
    residual = raw - shift
    length = np.linalg.norm(residual, axis=1)
    active = valid & (length >= .5) & global_ok
    hm = entropy(prob).clip(0, 1)
    # Each row collects active neighbors around one source patch.
    local = (NEAR <= args.radius) & active[None, :]
    support = local.sum(1)
    weights = local * confidence[None, :]
    angle = np.arctan2(residual[:, 1], residual[:, 0])
    bins = np.floor(angle * 4 / np.pi + .5).astype(int) % 8
    hist = weights @ np.eye(8)[bins]
    hist /= hist.sum(1, keepdims=True).clip(1e-12)
    reliable = active & (support >= 3)
    hd = np.where(reliable, entropy(hist).clip(0, 1), np.nan)
    coherence = np.linalg.norm(weights @ residual, axis=1) / (weights @ length + 1e-9)
    coherence = np.where(reliable, coherence.clip(0, 1), np.nan)
    strength = np.where(active, length / (length + args.sigma), 0.)
    # Preserve missing evidence as NaN in the maps and give it zero score.
    cscore = strength * np.nan_to_num(coherence)
    escore = strength * np.nan_to_num(1 - hd)
    labels = clusters(residual, active)
    importance = cscore * (1 - hm)
    return dict(change=(1 - s.diagonal()).clip(0, 2), raw=raw, magnitude=magnitude,
                similarity=confidence, valid=valid, global_ok=global_ok, shift=shift,
                residual=residual, active=active, support=support, match_entropy=hm,
                motion_entropy=hd, coherence=coherence, labels=labels,
                strength=strength, coherence_score=cscore, entropy_score=escore,
                cluster_score=strength * (labels > 0), importance=importance,
                cluster_importance=importance * (labels > 0))


def image_proxy(a, b):
    """Independent RGB motion proxy. This is not an object label."""
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (a, b)]
    flow = cv2.calcOpticalFlowFarneback(*gray, None, .5, 4, 21, 4, 7, 1.5, 0)
    flow = flow.reshape(N, PATCH, N, PATCH, 2)
    patches = np.median(flow, axis=(1, 3)).reshape(-1, 2) / PATCH
    return np.linalg.norm(patches - np.median(patches, axis=0), axis=-1)


def evaluate(m):
    row = dict(valid_fraction=m["valid"].mean(), active_fraction=m["active"].mean(),
               global_ok=int(m["global_ok"]), regions=m["labels"].max(),
               shift_x=m["shift"][0], shift_y=m["shift"][1],
               proxy_mean=m["proxy"].mean(), importance_mean=m["importance"].mean())
    for key in METHODS:
        score = m[key]
        k = 26
        cutoff = np.partition(score, -k)[-k]
        above, tie = score > cutoff, score == cutoff
        # Expected value under random tie-breaking, including zero scores.
        w = above.astype(float) + tie * ((k - above.sum()) / tie.sum())
        row[key + "_top26"] = np.dot(w, m["proxy"]) / k
    row["gain_over_change"] = row["importance_top26"] - row["change_top26"]
    return row


def panel(im, m, task, start, end, fps):
    board = Image.new("RGB", (832, 938), "#101927")
    draw = ImageDraw.Draw(board)
    draw.text((16, 12), f"EgoDex   /   {task}     {start} -> {end}     {start/fps:.2f} - {end/fps:.2f} s",
              fill="white", font_size=18)
    names = ("RGB source", "Feature change  0-1", "Raw matches", "Match entropy",
             "Direction entropy", "Coherence", "Residual motion", "Motion groups", "Importance")
    keys = (None, "change", None, "match_entropy", "motion_entropy", "coherence", None, None, "importance")
    for j, name in enumerate(names):
        x, y = 16 + (j % 3)*272, 76 + (j // 3)*282
        draw.text((x, y-23), name, fill="#d9eeff", font_size=16)
        tile = im.copy()
        if j in (2, 6):
            tile = (tile * .69).astype(np.uint8)
            motion = m["raw" if j == 2 else "residual"]
            mask = m["valid" if j == 2 else "active"]
            for i in np.flatnonzero(mask):
                a = (XY[i]*PATCH + 8).astype(int)
                b = np.rint(a + motion[i]*PATCH).astype(int)
                if np.any(a != b):
                    cv2.arrowedLine(tile, tuple(a), tuple(b), (64,255,210), 1, cv2.LINE_AA, tipLength=.26)
        elif j == 7:
            labels = m["labels"].reshape(N, N)
            hue = ((labels*67) % 180).astype(np.uint8)
            colors = cv2.cvtColor(np.stack([hue,hue*0+195,hue*0+255], -1), cv2.COLOR_HSV2RGB)
            colors[labels == 0] = 0
            tile = cv2.addWeighted(tile, .43, cv2.resize(colors,(256,256),interpolation=0), .57, 0)
        elif keys[j]:
            values = m[keys[j]].reshape(N, N)
            heat = cv2.applyColorMap(np.uint8(255*np.nan_to_num(values).clip(0,1)), cv2.COLORMAP_INFERNO)
            heat[~np.isfinite(values)] = (95,95,95)
            tile = cv2.addWeighted(tile, .32, cv2.resize(heat[:,:,::-1], (256,256), interpolation=0), .68, 0)
        board.paste(Image.fromarray(tile), (x,y))
    draw.text((16,909), "Dark to yellow   0 to 1     /     Gray   insufficient support     /     Arrows   source to target",
              fill="#c6d8e4", font_size=15)
    return board


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", type=Path, default=ROOT/"egodex/part1")
    p.add_argument("--cache", type=Path, default=ROOT/"egodex_embeddings")
    p.add_argument("--checkpoint", type=Path, default=ROOT/"jepa")
    p.add_argument("--out", type=Path, default=Path("visualizations/motion_pilot"))
    p.add_argument("--count", type=int, choices=range(5,11), default=8)
    p.add_argument("--episodes", nargs="+", help="Override count with task/id.mp4 paths relative to part")
    p.add_argument("--clips", type=int, default=36)
    p.add_argument("--tau", type=float, default=.07)
    p.add_argument("--sim", type=float, default=.5)
    p.add_argument("--sigma", type=float, default=1.)
    p.add_argument("--max-jump", type=float, default=5.)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fresh", action="store_true", help="Ignore existing caches without modifying them")
    a = p.parse_args()
    if min(a.tau,a.sigma,a.max_jump) <= 0 or a.clips < 2 or a.radius < 1 or not 0 < a.sim <= 1:
        p.error("Invalid threshold, radius or clip count")
    torch.set_num_threads(4)
    files = choose(a)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/"run.json").write_text(json.dumps(dict(vars(a), videos=files), default=str, indent=2))
    reader = Reader(a)
    summary = []
    for video in files:
        name = video.parent.name + "/" + video.stem
        print("Processing", name, flush=True)
        z, images, ends, fps, cached = reader.read(video)
        folder = a.out / name
        folder.mkdir(parents=True)
        rows, measures, pictures = [], [], []
        for i in range(len(z)-1):
            m = measure(z[i], z[i+1], a)
            m["proxy"] = image_proxy(images[i], images[i+1])
            measures.append(m)
            rows.append(dict(start=ends[i], end=ends[i+1], **evaluate(m)))
            img = panel(images[i],m,name,ends[i],ends[i+1],fps)
            if i == (len(z)-1)//2:
                img.save(folder/"middle.png")
            pictures.append(img.quantize(256))
        pictures[0].save(folder/"motion.gif", save_all=True, append_images=pictures[1:],
                         duration=round(2000*CLIP/fps), loop=0, optimize=False)
        np.savez_compressed(folder/"features.npz", xy=XY, frames=ends, fps=fps,
                            **{key: np.stack([m[key] for m in measures]) for key in measures[0]})
        write_csv(folder/"pairs.csv", rows)
        means = {k: np.mean([row[k] for row in rows]) for k in rows[0] if k not in ("start","end")}
        summary.append(dict(episode=name, cached=cached, pairs=len(rows), **means))
        write_csv(a.out/"summary.csv", summary)
    print("Mean gain over change (equal episode weight, patches):",
          np.mean([s["gain_over_change"] for s in summary]))


if __name__ == "__main__":
    main()
