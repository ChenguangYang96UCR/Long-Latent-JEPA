import torch
from transformers import VJEPA2Config, VJEPA2Model, VJEPA2VideoProcessor
from src.embedding import (
    ObservationEmbedding,
    prepare_rgb,
    camera_pose,
)

torch.manual_seed(42)
cfg = VJEPA2Config(crop_size=256, image_size=256, frames_per_clip=64,
                   hidden_size=64, num_attention_heads=4, num_hidden_layers=1,
                   pred_hidden_size=64, pred_num_attention_heads=4, pred_num_hidden_layers=1)
model = ObservationEmbedding(VJEPA2Model(cfg)).train()
frames = torch.randint(256, (16, 270, 480, 3), dtype=torch.uint8)
pixels = prepare_rgb(frames, VJEPA2VideoProcessor(size={"shortest_edge":256}, crop_size={"height":256,"width":256}))
camera = torch.eye(4).repeat(1, 16, 1, 1)
camera[..., 0, 3] = 1
joints = torch.eye(4).repeat(1, 16, 2, 6, 1, 1)
joints[..., 0, 3] = 3
joints[:, 0, 0, 1] = torch.nan
pose, confidence = camera_pose(camera, joints)
assert pose[0, 0, 0] == 2 and confidence[0, 0, 1] == 0 and pose.isfinite().all()
v, s = model(pixels, camera, joints)
assert v.shape == (1, 2, 16, 512) and s.shape == (1, 2, 8, 512)
(v.mean() + s.mean()).backward()
assert model.visual[1].weight.grad is not None and model.hand[0].weight.grad is not None
assert not model.encoder.training and all(p.grad is None for p in model.encoder.parameters())
pixels[:, 8:] = 0
v2, _ = model(pixels)
torch.testing.assert_close(v[:, 0], v2[:, 0])
assert not torch.allclose(v[:, 1], v2[:, 1])
print("PASS", v.shape, s.shape)
