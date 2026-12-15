"""Load a portable model bundle from an extracted package or its ZIP archive."""
import hashlib
from device import MODEL_DIR
import io
import json
from pathlib import Path

import torch
from device import DEVICE
from torchvision import transforms

from .local import LocalModels


def load_encoder(path):
    """Load frozen ViT-B/16. The host supplies the dinov3 library and backbone weights."""
    from dinov3.hub.backbones import dinov3_vitb16

    cfg = manifest()
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != cfg["backbone_sha256"]:
            raise ValueError("backbone weight checksum mismatch")
    net = dinov3_vitb16(pretrained=False)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.requires_grad_(False).eval().to(DEVICE)


def manifest():
    path = (MODEL_DIR/"candidates").joinpath("manifest.json")
    if not path.is_file():
        raise FileNotFoundError("Load the exported inference package with manifest.json and heads/")
    return json.loads(path.read_bytes())


def load_models(encoder, fold):
    """Reuse the caller's frozen encoder for the three local heads of a single fold."""
    cfg = manifest()
    name = f"F{fold}"
    if name not in cfg["heads"]:
        raise ValueError("unknown model set")
    payload = (MODEL_DIR/"candidates").joinpath("heads").joinpath(name+".pt").read_bytes()
    if hashlib.sha256(payload).hexdigest() != cfg["heads"][name]:
        raise ValueError("candidate weights checksum mismatch")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    transform = transforms.Compose([
        transforms.Resize((cfg["size"], cfg["size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    return LocalModels(encoder, transform, states)
