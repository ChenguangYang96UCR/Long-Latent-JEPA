"""EgoDex observation embeddings. Every output is available at clip END only."""
import os
from pathlib import Path

import torch
from torch import nn

CHECKPOINT = os.environ.get("VJEPA_CHECKPOINT", "/data/ycg/ucr_work/jepa")
CLIP = 8


def load_frozen_encoder(path=CHECKPOINT):
    """Load a local Hugging Face V-JEPA 2 snapshot without network access."""
    from transformers import VJEPA2Model

    root = Path(path).expanduser()
    if not root.exists():
        raise FileNotFoundError(root)
    if not (root / "config.json").is_file():
        configs = list(root.rglob("config.json")) if root.is_dir() else []
        if len(configs) != 1:
            raise ValueError(
                f"Found {len(configs)} configs under {root}. Set VJEPA_CHECKPOINT "
                "to one Hugging Face model directory. Standalone .pt/.pth files "
                "require a format-specific loader."
            )
        root = configs[0].parent
    encoder, info = VJEPA2Model.from_pretrained(
        str(root), local_files_only=True, output_loading_info=True
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete V-JEPA 2 checkpoint at {root}: {info}")
    return encoder.requires_grad_(False).eval()


def camera_pose(camera, joints, confidence=None):
    """World transforms [B,T,4,4], [B,T,2,6,4,4]. Left then right,
    each wrist followed by thumb, index, middle, ring and little fingertips.
    Returns 48 pose features and 12 reliability weights per frame.
    """
    if joints.shape != (*camera.shape[:2], 2, 6, 4, 4):
        raise ValueError("Expected two sets of six joint transforms per frame")
    local = torch.linalg.inv(camera.float())[:, :, None, None] @ joints.float()
    valid = torch.isfinite(local).all(dim=(-2, -1))
    if confidence is None:
        confidence = valid.float()
    if confidence.shape != valid.shape:
        raise ValueError("Expected confidence [B,T,2,6]")
    weights = torch.where(valid, confidence.float().nan_to_num().clamp(0, 1), 0.)
    local = torch.where((weights > 0)[..., None, None], local, 0.)
    xyz = local[..., :3, 3]
    rot = local[..., 0, :3, :2].transpose(-1, -2).flatten(-2)
    pose = torch.cat([xyz[..., 0, :], rot, xyz[..., 1:, :].flatten(-2)], -1)
    return pose.flatten(-2), weights.flatten(-2)


class ObservationEmbedding(nn.Module):
    """Input is processor-normalized RGB [B,T,3,H,W], T divisible by 8.
    No episode boundaries inside a sample. No padding or future targets.
    """
    def __init__(self, encoder, dim=512):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        cfg = encoder.config
        if cfg.tubelet_size != 2:
            raise ValueError("Expected 2-frame tubelets")
        self.patch = cfg.patch_size
        self.visual = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, dim))
        self.hand = nn.Sequential(nn.Linear(60, dim), nn.GELU(), nn.Linear(dim, dim))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def features(self, rgb):
        b, t, c, h, w = rgb.shape
        if not t or t % CLIP or c != 3 or h != w or h % (4 * self.patch):
            raise ValueError("Expected full 8-frame clips and square, grid-aligned RGB")
        n = h // self.patch
        # Independent calls bound encoder working memory as history grows.
        outputs = []
        for clip in rgb.split(CLIP, dim=1):
            x = self.encoder(pixel_values_videos=clip, skip_predictor=True).last_hidden_state
            # Raster order: tubelet, row, column. Preserve a 4x4 spatial grid.
            x = x.reshape(b, CLIP // 2, 4, n // 4, 4, n // 4, x.size(-1))
            outputs.append(x.mean((1, 3, 5)).flatten(1, 2))
        return torch.stack(outputs, 1)

    def forward(self, rgb, camera=None, joints=None, confidence=None):
        b, t = rgb.shape[:2]
        visual = self.visual(self.features(rgb).to(self.visual[1].weight.dtype))
        if camera is None and joints is None and confidence is None:
            return visual, None
        if camera is None or joints is None or camera.shape != (b, t, 4, 4):
            raise ValueError("Pass synchronized camera and joint transforms")
        pose, weights = camera_pose(camera, joints, confidence)
        hand = self.hand(torch.cat([pose, weights], -1).to(self.hand[0].weight.dtype))
        return visual, hand.reshape(b, t // CLIP, CLIP, -1)


def prepare_rgb(frames, processor):
    """One episode slice, uint8 RGB [T,H,W,3]. Keep all frames in order."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB [T,H,W,3]")
    video = frames.permute(0, 3, 1, 2).contiguous()
    pixels = processor(video, do_sample_frames=False, return_tensors="pt").pixel_values_videos
    if pixels.shape != (1, len(frames), 3, 256, 256):
        raise ValueError("Expected 256px frames at original cadence")
    return pixels
