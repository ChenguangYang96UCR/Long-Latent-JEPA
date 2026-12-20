import torch
from transformers import VJEPA2Model, AutoVideoProcessor

CHECKPOINT = "/data/ycg/ucr_work/jepa"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load processor
processor = AutoVideoProcessor.from_pretrained(
    CHECKPOINT,
    local_files_only=True,
)

# Load pretrained model
encoder = VJEPA2Model.from_pretrained(
    CHECKPOINT,
    local_files_only=True,
)

# Freeze encoder
encoder.requires_grad_(False)
encoder.eval()
encoder.to(device)

# Model information
print("Device:", device)
print("Hidden size:", encoder.config.hidden_size)
print("Patch size:", encoder.config.patch_size)
print("Tubelet size:", encoder.config.tubelet_size)
print("Layers:", encoder.config.num_hidden_layers)

total = sum(p.numel() for p in encoder.parameters())
trainable = sum(
    p.numel() for p in encoder.parameters()
    if p.requires_grad
)

print(f"Total parameters: {total / 1e6:.2f}M")
print(f"Trainable parameters: {trainable / 1e6:.2f}M")