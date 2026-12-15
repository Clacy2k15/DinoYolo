"""Single-image main gate and lazy peak95 forwarding with one frozen ViT."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F
from torchvision import transforms


def verified(root, file, digest):
    path = Path(root) / file
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Weight checksum mismatch for {file}")
    return torch.load(path, map_location="cpu", weights_only=True)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        q, k, v = self.qkv(x).reshape(*x.shape[:2], 3, 12, 64).permute(2, 0, 3, 1, 4)
        q, k = F.elu(q)+1., F.elu(k)+1.
        kv = torch.einsum("...sd,...se->...de", k, v)
        scale = 1. / (torch.einsum("...sd,...d->...s", q, k.sum(dim=-2)) + 1e-8)
        values = torch.einsum("...de,...sd,...s->...se", kv, q, scale)
        return self.proj(values.transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-8)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-8)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(768, 3072)
        self.mlp.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class Reconstruction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.groups = cfg["groups"]
        self.bottleneck = nn.ModuleList([
            nn.Sequential(nn.Linear(768, 256)),
            nn.Sequential(nn.Linear(256, 3072), nn.GELU(), nn.Identity(), nn.Linear(3072, 768))])
        self.decoder = nn.ModuleList(Block() for _ in range(8))
        xy = torch.arange(-2, 3, device=DEVICE, dtype=torch.float32)
        kernel = torch.exp(-(xy[:, None]**2 + xy[None, :]**2) / (2*cfg["gaussian_sigma"]**2))
        self.register_buffer("kernel", (kernel/kernel.sum())[None, None], persistent=False)

    def forward(self, tokens):
        layers = tokens.unbind(dim=1)
        decoded = []
        with autocast_context():
            x = tokens.mean(dim=1)
            for layer in self.bottleneck:
                x = layer(x)
            for block in self.decoder:
                x = block(x)
                decoded.append(x)
        decoded.reverse()
        maps = []
        for group in self.groups:
            en = torch.stack([layers[i].float() for i in group], dim=1).mean(dim=1)
            de = torch.stack([decoded[i].float() for i in group], dim=1).mean(dim=1)
            en = F.layer_norm(en[:, 5:] - en[:, :1], (768,), eps=1e-8)
            a, b = (v.transpose(1, 2).reshape(-1, 768, 28, 28).contiguous() for v in (en, de[:, 5:]))
            heat = (1-F.cosine_similarity(a, b))[:, None]
            maps.append(F.interpolate(heat, (448, 448), mode="bilinear", align_corners=True))
        return F.conv2d(torch.stack(maps).mean(0), self.kernel, padding=2)[0, 0]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls = nn.Linear(768, 1)
        self.patch = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU(),
                                   nn.Identity(), nn.Linear(64, 1))
        self.combine = nn.Linear(3, 1)

    def forward(self, tokens):
        whole = self.cls(tokens[:, -1, 0].float())
        patches = self.patch(tokens[:, [3, 7], 5:].float()).squeeze(-1)
        local = patches.topk(8, dim=-1).values.mean(-1)
        return self.combine(torch.cat((whole, local), dim=1)).item()


class Rescue(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(1536, 96, 1, bias=False), nn.GroupNorm(8, 96), nn.GELU())
        self.local = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1, groups=4, bias=False),
                                   nn.GroupNorm(8, 96), nn.GELU())
        self.mask = nn.Conv2d(96, 4, 1)

    def forward(self, tokens):
        z = F.layer_norm(tokens[:, [3, 7], 5:].float(), (768,))
        x = z.permute(0, 1, 3, 2).reshape(1, 1536, 28, 28).half().float().clamp(-3, 3)
        y = x-x.mean((2, 3), keepdim=True)
        y = y*(y.square().mean((2, 3), keepdim=True)+.0025).rsqrt()
        x = (y.clamp(-5, 5)+.65*x).half().to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
        with autocast_context():
            z = self.reduce(x - .55*x.mean((2, 3), keepdim=True))
            logits = self.mask(z + self.local(z))
        return logits.float().sigmoid().amax().item()


@dataclass(frozen=True)
class Decision:
    stage1_ng: bool
    forward: bool
    score: float
    threshold: float
    peak: float | None


def route(score, threshold, rescue):
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise ValueError("nonfinite decision")
    ng = score >= threshold
    peak = None
    if not ng and score >= threshold - 3.:
        peak = float(rescue())
        if not 0. <= peak <= 1.:
            raise ValueError("invalid rescue score")
    return Decision(ng, ng or (peak is not None and peak >= .95), score, threshold, peak)


def load_encoder(directory):
    from dinov3.hub.backbones import dinov3_vitb16
    data = json.loads((Path(directory)/"gate.json").read_bytes())
    encoder = dinov3_vitb16(pretrained=False)
    encoder.load_state_dict(verified(directory, "encoder.pth", data["encoder_sha256"]))
    return encoder.to(DEVICE).requires_grad_(False).eval()


class Gate:
    def __init__(self, directory, fold, encoder=None):
        data = json.loads((Path(directory)/"gate.json").read_bytes())
        name = f"gate{fold}.pt"
        weights = verified(directory, name, data["heads"][name])
        self.encoder = load_encoder(directory) if encoder is None else encoder
        cfg = data["config"]
        self.transform = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor(),
                                             transforms.Normalize(cfg["normalize_mean"], cfg["normalize_std"])])
        self.layers = cfg["target_layers"]
        self.threshold = weights["threshold"]
        self.fusion = weights["fusion"]
        self.decoder = Reconstruction(cfg)
        self.head = Classifier()
        self.rescue = Rescue()
        for key, net in (("decoder", self.decoder), ("head", self.head), ("rescue", self.rescue)):
            net.load_state_dict(weights[key], strict=True)
            net.requires_grad_(False).eval().to(DEVICE)
        self.rescue.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def classify(self, image, *, mark=None):
        x = self.transform(image.convert("RGB"))[None].to(DEVICE)
        with autocast_context():
            layers = self.encoder._get_intermediate_layers_not_chunked(x, self.layers)
        tokens = torch.stack([v.to(FAST_DTYPE) for v in layers], dim=1)
        if mark:
            mark("encoder")
        heat = self.decoder(tokens).cpu().numpy()
        top = np.partition(heat.ravel(), -2008)[-2008:].mean(dtype=np.float32)
        z = np.array([[top, self.head(tokens)]], dtype=np.float32)
        f = self.fusion
        z -= f["mean0"].numpy()
        z /= f["scale0"].numpy()
        raw = z @ f["coef"].numpy().T + f["intercept"].numpy()
        return float(np.float32(float(raw[0, 0]) + f["offset"])), tokens, heat

    @torch.inference_mode()
    def predict(self, image):
        score, tokens, _ = self.classify(image)
        return route(score, self.threshold, lambda: self.rescue(tokens))
