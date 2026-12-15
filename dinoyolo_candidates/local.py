"""Inference-only local heads. The caller supplies a frozen ViT-B/16 and RGB transform."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F

from .geometry import box, decode


class LocalHead(nn.Module):
    """One checkpoint per head. Only the backbone input is shared."""

    def __init__(self, kind):
        super().__init__()
        if kind not in ("repair", "contour", "context"):
            raise ValueError(kind)
        self.kind = kind
        self.down = nn.Sequential(
            nn.Conv2d(2304, 192, 1, groups=3, bias=False), nn.GroupNorm(12, 192), nn.GELU(),
            nn.Conv2d(192, 128, 1, bias=False), nn.GroupNorm(8, 128), nn.GELU())
        self.branch = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, groups=8, bias=False), nn.GroupNorm(8, 128),
            nn.GELU(), nn.Conv2d(128, 128, 1))
        self.labels = nn.Conv2d(128, 69, 1)
        self.up = nn.Sequential(
            nn.Conv2d(128, 256, 1), nn.PixelShuffle(2), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.PixelShuffle(2))
        self.detail = nn.Sequential(
            nn.Conv2d(22 if kind == "context" else 24, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32), nn.GELU(), nn.Conv2d(32, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 1 if kind == "repair" else 2, 1))
        if kind == "contour":
            self.quality = nn.Sequential(
                nn.Conv2d(6, 24, 3, padding=1, stride=2), nn.GELU(),
                nn.Conv2d(24, 32, 3, padding=1, stride=2), nn.GELU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))

    def forward(self, features, rgb, hint):
        z = self.down(features - .35*features.mean((2, 3), keepdim=True))
        z = z + self.branch(z)
        classes = self.labels(z).float()
        texture = (rgb - F.avg_pool2d(rgb, 9, 1, 4, count_include_pad=False)).clamp(-1, 1)
        parts = [self.up(z), rgb, texture]
        if self.kind != "context":
            parts.extend([hint, F.avg_pool2d(hint, 15, 1, 7)])
        pred = self.detail(torch.cat(parts, 1)).float()
        mask = pred[:, :1].sigmoid()
        edge = pred[:, 1:2].tanh() if self.kind != "repair" else None
        quality = None
        if self.kind == "contour":
            pts = torch.cat([hint, mask, (mask-hint).abs(), mask*hint, edge, (mask-.5).abs()], 1)
            quality = self.quality(F.avg_pool2d(pts, 2)).float().view(-1)
        return mask, edge, classes, quality


def whiten(x):
    x = x.float().clamp(-3, 3)
    y = x - x.mean((2, 3), keepdim=True)
    y = y*(y.square().mean((2, 3), keepdim=True) + .0025).rsqrt()
    return (y.clamp(-5, 5) + .65*x).half()


def encode_views(encoder, pixels):
    with autocast_context():
        layers = encoder._get_intermediate_layers_not_chunked(pixels.to(DEVICE), [3, 7, 11])
    z = torch.stack([F.layer_norm(v.float(), (768,)) for v in layers], 1)
    patches = z[:, :, 5:].transpose(2, 3).reshape(-1, 2304, 28, 28)
    return whiten(patches.half())


def roi(image, mask, rect, transform):
    x, y, u, v = rect
    pixels = transform(image.crop(rect).convert("RGB"))
    hint = cv2.resize(mask[y:v, x:u].astype(np.float32), (112, 112), interpolation=cv2.INTER_AREA)
    return pixels, torch.from_numpy(hint)


def classify(logits, prior):
    w = F.avg_pool2d(prior, 4)
    return ((w*logits).sum((2, 3))/w.sum((2, 3)).clamp_min(.0001)).softmax(1)


@dataclass(frozen=True)
class LocalPrediction:
    boxes: tuple
    repair: tuple
    contour: tuple
    context: tuple


class LocalModels:
    """CUDA inference. Head weights are plain state dicts, independent of training checkpoints."""

    def __init__(self, encoder, transform, states):
        self.encoder = encoder
        self.transform = transform
        self.heads = {}
        for kind in ("repair", "contour", "context"):
            model = LocalHead(kind)
            model.load_state_dict(states[kind], strict=True)
            self.heads[kind] = model.to(DEVICE, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def predict(self, requests, read_image, pool, *, widths=None):
        """Ordered (image handle, Candidate) pairs. Keep memory bounded at 16 views."""
        if widths is not None and len(widths) != len(requests)*2:
            raise ValueError("one encoder width per view")
        for start in range(0, len(requests), 8):
            chunk = requests[start:start+8]
            images = {k: read_image(k) for k in dict.fromkeys(k for k, _ in chunk)}
            def prepare(request):
                k, c = request
                image = images[k]
                shape = image.height, image.width
                mask = decode(c.png, shape)
                boxes = tuple(box(c.png, shape, s) for s in (2.25, 3.75))
                return boxes, [roi(image, mask, r, self.transform) for r in boxes]
            rows = list(pool.map(prepare, chunk))
            pixels, hints = zip(*(pair for _, pairs in rows for pair in pairs))
            x = torch.stack(pixels)
            # Batch width affects BF16 kernels. Never mix widths or pad across heads.
            groups = {}
            for i in range(len(pixels)):
                width = widths[2*start+i] if widths is not None else 8
                if not 1 <= width <= 8:
                    raise ValueError("invalid encoder width")
                groups.setdefault(width, []).append(i)
            features = [None]*len(pixels)
            for width, indices in groups.items():
                for a in range(0, len(indices), width):
                    ids = indices[a:a+width]
                    padded = ids + [ids[-1]]*(width-len(ids))
                    z = encode_views(self.encoder, x[padded])
                    for i, value in zip(ids, z[:len(ids)], strict=True):
                        features[i] = value
            shared = torch.stack(features).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
            rgb = F.avg_pool2d(x, 4).half().to(DEVICE).float()
            hint = F.avg_pool2d(torch.stack(hints)[:, None].to(DEVICE), 5, 1, 2)
            outputs = []
            for kind, model in self.heads.items():
                with autocast_context():
                    m, d, c, q = model(shared, rgb, hint)
                probs = classify(c, m if kind == "repair" else hint)
                values = [m[:, 0].half()]
                if d is not None:
                    values.append(d[:, 0].half())
                values.append(probs)
                if q is not None:
                    values.append(q.sigmoid())
                outputs.append([v.cpu().numpy() for v in values])
            for i, (boxes, _) in enumerate(rows):
                yield LocalPrediction(boxes, *(tuple(v[2*i:2*i+2] for v in values) for values in outputs))
