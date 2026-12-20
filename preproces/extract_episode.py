"""Extract one episode with frozen V-JEPA 2. Each clip is available at its end."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from transformers import AutoVideoProcessor

from src.embedding import CLIP, load_frozen_encoder, prepare_rgb

ROOT = Path('/data/ycg/ucr_work')


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=ROOT/'egodex/part1/add_remove_lid/0.mp4')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'jepa')
    p.add_argument('--out', type=Path, default=ROOT/'egodex_embeddings')
    args = p.parse_args()
    video = args.video.resolve()
    output = args.out / video.parent.parent.name / video.parent.name / (video.stem + '.pt')
    if output.exists():
        raise FileExistsError(output)
    with h5py.File(video.with_suffix('.hdf5'), 'r') as f:
        n = len(f['transforms/camera'])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0 or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n or n < CLIP:
        raise ValueError('Check video length and camera alignment')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    proc = AutoVideoProcessor.from_pretrained(str(args.checkpoint), local_files_only=True)
    model = load_frozen_encoder(str(args.checkpoint)).to(device)
    cfg = model.config
    grid = 256 // cfg.patch_size
    print(video, n, fps, device, grid, cfg.hidden_size, flush=True)
    features = []
    try:
        for start in range(0, n - CLIP + 1, CLIP):
            frames = []
            for i in range(CLIP):
                ok, image = cap.read()
                if not ok:
                    raise IOError(f'Cannot decode frame {start+i}')
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            pixels = prepare_rgb(torch.from_numpy(np.stack(frames)), proc)
            tokens = model(pixel_values_videos=pixels.to(device), skip_predictor=True).last_hidden_state
            z = tokens.reshape(CLIP // cfg.tubelet_size, grid, grid, cfg.hidden_size)
            features.append(z.half().cpu())
    finally:
        cap.release()
    z = torch.stack(features)
    if not torch.isfinite(z).all() or z.float().std() == 0:
        raise ValueError('Invalid embeddings')
    ends = torch.arange(CLIP - 1, n, CLIP)
    record = dict(z=z, end_frame=ends, fps=fps, video=str(video), frames=n,
                  clip_size=CLIP, tubelet=cfg.tubelet_size, patch=cfg.patch_size,
                  checkpoint=str(args.checkpoint), tail_frames=n % CLIP)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save(record, stream)
    print('Saved', output, tuple(z.shape), z.dtype, 'tail', n % CLIP)
    if device == 'cuda':
        print('Peak allocated MiB', round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == '__main__':
    main()
