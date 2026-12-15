"""Residual mask refinement at native geometry."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROTATE = frozenset(('carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'screw', 'tile', 'wood'))
FLIP = frozenset(('bottle', 'capsule', 'pill', 'toothbrush', 'zipper'))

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

def restore(local, box, original, threshold):
    scaled = cv2.resize(local, (box.side, box.side), interpolation=cv2.INTER_LINEAR)
    source, dest = box.slices(original.shape)
    mask = original.copy()
    mask[source] = scaled[dest] >= threshold
    return mask if mask.any() else original

MAP_NAMES = ('weighted_mean', 'max_member', 'best_member')
PRIORS = ('weighted_mean', 'mean_max_half', 'best_member')
TTA_PRODUCTS = ROTATE | FLIP


class RefinerV2(Refiner):
    def __init__(self, settings):
        super().__init__(settings, input_channels=8)


def bounded(delta):
    return 6. * torch.tanh(delta.float() / 6.)

def forward_views(model, x, products, name, tta):
    if tta and name in TTA_PRODUCTS:
        both = model(torch.cat([x, x.flip(-1)]), products.repeat(2)).float()
        natural, mirrored = both.chunk(2)
        return (natural + mirrored.flip(-1)) * .5
    return model(x, products).float()


def base_prior(triplet, name):
    mean, maximum, seed = triplet
    if name == 'weighted_mean':
        return mean
    if name == 'best_member':
        return seed
    assert name == 'mean_max_half'
    return .5 * mean + .5 * maximum


def consensus(mean, maximum, votes):
    if votes == 1:
        return 0.
    a, b = mean >= .5, maximum >= .5
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def patch(rgb, b, a, triplet, box, size):
    return np.concatenate([crop(rgb, box, size, fill=114).transpose(2, 0, 1).astype(np.float32) / 255.,
                           np.stack([crop(p, box, size) for p in (b, a, *triplet)])])

@dataclass
class Prepared:
    masks: np.ndarray
    boxes: list
    prior: np.ndarray
    delta: np.ndarray
    agreement: np.ndarray

    def probabilities(self, alpha, gamma):
        if not alpha:
            return [None] * len(self.masks)
        amount = alpha * (1. - gamma * self.agreement)
        result = []
        for p, d, weight in zip(self.prior, self.delta, amount, strict=True):
            if not weight or not d.any():
                result.append(None)
                continue
            clipped = p.clip(.02, .98)
            score = np.log(clipped / (1. - clipped)) + np.float32(weight) * d
            result.append(np.where(d == 0., p, 1. / (1. + np.exp(-score))))
        return result

    def apply(self, option):
        return np.asarray([original if p is None else restore(p, box, original, option['tau_ref'])
                           for p, box, original in zip(self.probabilities(option['alpha'], option['gamma']),
                                                       self.boxes, self.masks, strict=True)], dtype=bool).reshape(self.masks.shape)
