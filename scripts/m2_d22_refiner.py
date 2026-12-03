# D22 殘差 U-Net 與精修遮罩的 ROI 擷取和原圖還原。
"""D22 residual U-Net and aligned ROI input/output geometry."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from m2_d15_data import FLIP, ROTATE
from m2_d16_model import mask_box


class Residual(nn.Module):
    def __init__(self, incoming, width):
        super().__init__()
        mid = width // 2
        self.layers = nn.Sequential(nn.Conv2d(incoming, mid, 3, padding=1, bias=False), nn.GroupNorm(8, mid),
                                    nn.SiLU(), nn.Conv2d(mid, width, 3, padding=1, bias=False),
                                    nn.GroupNorm(8, width))
        self.skip = nn.Identity() if incoming == width else nn.Conv2d(incoming, width, 1, bias=False)

    def forward(self, x):
        return F.silu(self.skip(x) + self.layers(x))


# 在既有遮罩的局部範圍預測殘差，供精修輸出使用。
class Refiner(nn.Module):
    def __init__(self, settings, input_channels=6):
        super().__init__()
        a, b, c, d = settings['refiner_channels']
        self.down = nn.ModuleList([Residual(input_channels, a), Residual(a, b), Residual(b, c), Residual(c, d)])
        self.bridge = Residual(d, d)
        self.film = nn.Embedding(15, 2 * d)
        self.up = nn.ModuleList([Residual(d + c, c), Residual(c + b, b), Residual(b + a, a)])
        self.final = nn.Conv2d(a, 1, 1)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, x, product):
        skips = []
        for i, block in enumerate(self.down):
            if i:
                x = F.avg_pool2d(x, 2)
            x = block(x)
            skips.append(x)
        scale, shift = self.film(product).chunk(2, dim=1)
        x = self.bridge(x) * (1. + scale[:, :, None, None]) + shift[:, :, None, None]
        for block, skip in zip(self.up, reversed(skips[:-1]), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.final(x)


def logits(prior, delta, alpha=1.):
    return torch.logit(prior.float().clamp(1e-4, 1. - 1e-4)) + alpha * delta.float()


def probability(prior, delta, alpha):
    if alpha == 0.:
        return prior
    return torch.where(delta == 0., prior, logits(prior, delta, alpha).sigmoid())


def loss(value, truth):
    prob = value.sigmoid().flatten(1)
    target = truth.flatten(1)
    overlap = (prob * target).sum(1)
    dice = (2. * overlap + 1.) / (prob.sum(1) + target.sum(1) + 1.)
    return .5 * F.binary_cross_entropy_with_logits(value, truth) + .5 * (1. - dice.mean())


@dataclass(frozen=True)
class Window:
    x: int
    y: int
    side: int

    def slices(self, shape):
        h, w = shape
        x, y, side = self.x, self.y, self.side
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + side), min(h, y + side)
        return (slice(y0, y1), slice(x0, x1)), (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))


def window(box):
    x0, y0, x1, y1 = box
    side = max(128, math.ceil(2. * max(x1 - x0, y1 - y0)))
    return Window(math.floor((x0 + x1 - side) / 2), math.floor((y0 + y1 - side) / 2), side)


def crop(value, box, size, *, fill=0, nearest=False):
    source, dest = box.slices(value.shape[:2])
    canvas = np.full((box.side, box.side, *value.shape[2:]), fill, dtype=value.dtype)
    canvas[dest] = value[source]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def input_patch(rgb, b, a, prior, box, size):
    values = [crop(rgb, box, size, fill=114).astype(np.float32).transpose(2, 0, 1) / 255.]
    values.extend(crop(heat, box, size)[None].astype(np.float32, copy=False) for heat in (b, a, prior))
    return np.concatenate(values)


# 將局部精修遮罩放回對應的原圖位置。
def restore(local, box, original, threshold):
    scaled = cv2.resize(local, (box.side, box.side), interpolation=cv2.INTER_LINEAR)
    source, dest = box.slices(original.shape)
    mask = original.copy()
    mask[source] = scaled[dest] >= threshold
    return mask if mask.any() else original


OPERATIONS = ('truncate', 'morph', 'affine', 'ellipse', 'blur')


def degrade(mask, rng, *, operations=None, good=None):
    original = mask > 0
    value = original.astype(np.float32)
    good = rng.random() >= .75 if good is None else good
    if operations is None:
        operations = ('affine', 'blur') if good else tuple(rng.choice(OPERATIONS, int(rng.integers(1, 4)), replace=False))
    for op in operations:
        box = mask_box(value >= max(.05, float(value.max()) * .5))
        left, top, right, bottom = box
        if right == left or bottom == top:
            value = original.astype(np.float32)
            left, top, right, bottom = mask_box(original)
        w, h = right - left, bottom - top
        if op == 'truncate':
            direction, ratio = int(rng.integers(4)), rng.uniform(.20, .50)
            if direction == 0:
                value[:, :left + round(w * ratio)] = 0
            elif direction == 1:
                value[:, right - round(w * ratio):] = 0
            elif direction == 2:
                value[:top + round(h * ratio)] = 0
            else:
                value[bottom - round(h * ratio):] = 0
        elif op == 'morph':
            radius = int(rng.integers(2, 15))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            value = (cv2.erode if rng.random() < .5 else cv2.dilate)(value, kernel)
        elif op == 'affine':
            center = ((left + right) / 2., (top + bottom) / 2.)
            transform = cv2.getRotationMatrix2D(center, 0., 1. if good else rng.uniform(.75, 1.25))
            transform[:, 2] += rng.uniform(-2, 2., 2) if good else rng.uniform(-.12, .12, 2) * max(w, h)
            value = cv2.warpAffine(value, transform, value.shape[::-1], flags=cv2.INTER_LINEAR)
        elif op == 'ellipse':
            value = cv2.ellipse(np.zeros_like(value), ((left + right) // 2, (top + bottom) // 2),
                                (max(1, round(w * rng.uniform(.40, .70))), max(1, round(h * rng.uniform(.40, .70)))),
                                float(rng.uniform(-15, 15)), 0, 360, 1., -1)
        elif op == 'blur':
            value = cv2.GaussianBlur(value, (0, 0), rng.uniform(.45, 1.) if good else rng.uniform(1., 4.))
        else:
            raise ValueError(op)
    if not value.any():
        value = cv2.GaussianBlur(original.astype(np.float32), (0, 0), 1.)
    return (value / max(float(value.max()), 1e-7) * rng.uniform(.85 if good else .35, .95)).astype(np.float32)


def geometric(x, truth, name, rng):
    if name in ROTATE | FLIP and rng.random() < .5:
        x, truth = x[..., ::-1], truth[..., ::-1]
    if name in ROTATE:
        if rng.random() < .5:
            x, truth = x[..., ::-1, :], truth[..., ::-1, :]
        turns = int(rng.integers(4))
        x, truth = np.rot90(x, turns, axes=(-2, -1)), np.rot90(truth, turns, axes=(-2, -1))
    return np.ascontiguousarray(x), np.ascontiguousarray(truth)


# 建立對齊的局部訓練樣本，對各輸入通道採用同一幾何。
def training_patch(rgb, b, a, mask, name, settings, rng):
    prior = degrade(mask, rng)
    box = window(mask_box(prior >= float(prior.max()) * .5))
    size = settings['refiner_size']
    x = input_patch(rgb, b, a, prior, box, size)
    y = crop(mask.astype(np.float32), box, size, nearest=True)[None]
    x, y = geometric(x, y, name, rng)
    hsv = cv2.cvtColor(x[:3].transpose(1, 2, 0), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-4., 4.)) % 360.
    hsv[..., 1:] = np.clip(hsv[..., 1:] * rng.uniform(.95, 1.05, 2), 0., 1.)
    x[:3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).transpose(2, 0, 1)
    return x, y
