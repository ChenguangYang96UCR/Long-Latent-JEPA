"""Plan or write full-episode V-JEPA 2 caches for extracted EgoDex videos."""
import argparse
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/data/ycg/ucr_work")
CLIP = 8
SHAPE = (4, 16, 16, 1024)
GIB = 1024**3
CLIP_BYTES = math.prod(SHAPE) * 2


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "egodex")
    p.add_argument("--cache", type=Path, default=ROOT / "egodex_embeddings")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "jepa")
    p.add_argument("--splits", nargs="+", help="Only scan these directories, e.g. part1 part2")
    p.add_argument("--batch-size", type=int, default=4, help="Independent clips per forward pass")
    p.add_argument("--device", default="cuda")
    p.add_argument("--reserve-gib", type=float, default=20)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0, help="Zero-based worker index")
    p.add_argument("--write", action="store_true", help="Encode missing videos after planning")
    a = p.parse_args()
    if a.batch_size < 1 or not 0 <= a.shard < a.shards or not 0 <= a.reserve_gib < math.inf:
        p.error("Invalid batch size, shard index/count, or disk reserve")
    a.root, a.cache, a.checkpoint = (x.resolve() for x in (a.root, a.cache, a.checkpoint))
    if a.splits and any(Path(s).name != s or s == ".." for s in a.splits):
        p.error("Use simple split directory names")
    return a


def probe(video):
    cap = cv2.VideoCapture(str(video))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or frames <= 0 or not 0 < fps < math.inf:
            raise ValueError("Invalid video metadata")
        return frames, fps
    finally:
        cap.release()


def validate(path, video, checkpoint, frames):
    # Inspect tensor metadata and the short frame index without reading all feature pages.
    r = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    count = frames // CLIP
    if (Path(r["video"]).resolve() != video or Path(r["checkpoint"]).resolve() != checkpoint
            or r["clip_size"] != CLIP or r["z"].shape != (count, *SHAPE)
            or r["z"].dtype != torch.float16
            or not torch.equal(r["end_frame"], torch.arange(count) * CLIP + CLIP - 1)
            or r.get("source_bytes", video.stat().st_size) != video.stat().st_size
            or r.get("source_mtime_ns", video.stat().st_mtime_ns) != video.stat().st_mtime_ns):
        raise ValueError(f"Incompatible or incomplete cache, preserved at {path}")


def check_space(a, required):
    parent = next(p for p in (a.cache, *a.cache.parents) if p.exists())
    free = shutil.disk_usage(parent).free
    if not required:
        return free
    if free < required + a.reserve_gib * GIB:
        raise SystemExit(f"Insufficient space: {free/GIB:.2f} GiB free, "
                         f"{required/GIB:.2f} GiB needed plus {a.reserve_gib} GiB reserve")
    return free


def load_encoder(a):
    from transformers import AutoVideoProcessor, VJEPA2Model

    proc = AutoVideoProcessor.from_pretrained(str(a.checkpoint), local_files_only=True)
    model, info = VJEPA2Model.from_pretrained(
        str(a.checkpoint), local_files_only=True, output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError("Incomplete checkpoint")
    return proc, model.requires_grad_(False).eval().to(a.device)


@torch.inference_mode()
def encode(a, proc, model, video, path, frames, fps):
    source = video.stat()
    count = frames // CLIP
    z = torch.empty((count, *SHAPE), dtype=torch.float16, device="cpu")
    cap = cv2.VideoCapture(str(video))
    try:
        for start in range(0, count, a.batch_size):
            batch = []
            for i in range(start, min(start + a.batch_size, count)):
                clip = []
                for j in range(CLIP):
                    ok, bgr = cap.read()
                    if not ok:
                        raise IOError(f"Decode failed at frame {i * CLIP + j}")
                    clip.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                rgb = torch.from_numpy(np.stack(clip)).permute(0, 3, 1, 2).contiguous()
                pixels = proc(rgb, return_tensors="pt", do_sample_frames=False).pixel_values_videos
                if pixels.shape != (1, CLIP, 3, 256, 256):
                    raise ValueError(f"Unexpected processor output {pixels.shape}")
                batch.append(pixels)
            # Batch independent clips along B, never along the temporal axis.
            y = model(pixel_values_videos=torch.cat(batch).to(a.device),
                      skip_predictor=True).last_hidden_state
            if y.shape != (len(batch), 1024, 1024):
                raise ValueError(f"Unexpected encoder output {y.shape}")
            features = y.reshape(len(batch), *SHAPE).half()
            if not torch.isfinite(features).all() or (features.abs().amax(-1) == 0).any():
                raise ValueError(f"Invalid embeddings in batch starting at clip {start}")
            z[start:start + len(batch)].copy_(features)
            del y, features
        # A wrong frame count could otherwise silently drop complete clips.
        for _ in range(frames % CLIP):
            if not cap.grab():
                raise IOError("Truncated trailing frames")
        if cap.grab():
            raise IOError("More frames than reported by the video metadata")
    finally:
        cap.release()

    current = video.stat()
    if (current.st_size, current.st_mtime_ns) != (source.st_size, source.st_mtime_ns):
        raise IOError("Source changed during extraction")
    record = dict(video=str(video), checkpoint=str(a.checkpoint), fps=fps, frames=frames,
                  source_bytes=source.st_size, source_mtime_ns=source.st_mtime_ns,
                  clip_size=CLIP, end_frame=torch.arange(count) * CLIP + CLIP - 1, z=z)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete files. A hard link fails safely if another worker won the race.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp") as tmp:
        torch.save(record, tmp)
        tmp.flush()
        validate(Path(tmp.name), video, a.checkpoint, frames)
        path.hardlink_to(tmp.name)


def main():
    a = options()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    roots = [a.root / s for s in a.splits] if a.splits else [a.root]
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f"Missing input directory: {root}")
    videos = sorted({p for root in roots for p in root.rglob("*")
                     if p.suffix.lower() == ".mp4" and p.is_file()})
    if not videos:
        raise SystemExit("No extracted MP4 videos found")
    videos = videos[a.shard::a.shards]
    print("Videos by directory:", dict(Counter(p.relative_to(a.root).parts[0] for p in videos)))
    jobs, existing, failed, short = [], 0, 0, 0
    for i, video in enumerate(videos, 1):
        if i % 500 == 0:
            print(f"Scanned {i}/{len(videos)}", flush=True)
        path = a.cache / video.relative_to(a.root).with_suffix(".pt")
        try:
            frames, fps = probe(video)
            if frames < CLIP:
                short += 1
                print(f"SHORT {video}: {frames} frames")
            elif path.exists():
                validate(path, video, a.checkpoint, frames)
                existing += 1
            else:
                jobs.append((video, path, frames, fps))
        except Exception as exc:
            failed += 1
            print(f"ERROR {video}: {exc}", flush=True)

    clips = sum(frames // CLIP for _, _, frames, _ in jobs)
    required = clips * CLIP_BYTES + len(jobs) * 16384 + clips * 8
    print(f"Cached={existing} pending={len(jobs)} short={short} errors={failed} "
          f"new_clips={clips} estimated_new_storage={required/GIB:.2f} GiB", flush=True)
    free = check_space(a, required)
    print(f"Free space={free/GIB:.2f} GiB, reserve={a.reserve_gib:g} GiB", flush=True)
    if not a.write:
        print("Plan only. Add --write to generate the missing caches.")
    elif jobs:
        proc, model = load_encoder(a)
        for i, (video, path, frames, fps) in enumerate(jobs, 1):
            check_space(a, (frames // CLIP) * (CLIP_BYTES + 8) + 16384)
            try:
                encode(a, proc, model, video, path, frames, fps)
                print(f"[{i}/{len(jobs)}] SAVED {path}", flush=True)
            except (RuntimeError, MemoryError):
                raise
            except Exception as exc:
                failed += 1
                print(f"ERROR {video}: {exc}", flush=True)
                if isinstance(exc, OSError) and exc.errno is not None:
                    raise
    if failed:
        raise SystemExit(f"{failed} errors. Review ERROR lines before retrying.")


if __name__ == "__main__":
    main()
