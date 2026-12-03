# 八通道遮罩共識精修器 RefinerV2，以及混合來源的訓練樣本。
"""Eight-channel consensus refiner and its mixed-domain training examples."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from m2_d15_data import FLIP, ROTATE
from m2_d16_model import mask_box
from m2_d22_refiner import Refiner, crop, geometric, window


MAP_NAMES = ('weighted_mean', 'max_member', 'best_member')
PRIORS = ('weighted_mean', 'mean_max_half', 'best_member')
TTA_PRODUCTS = ROTATE | FLIP


class RefinerV2(Refiner):
    def __init__(self, settings):
        super().__init__(settings, input_channels=8)


def bounded(delta):
    return 6. * torch.tanh(delta.float() / 6.)


def logits(prior, delta, alpha=1.):
    return torch.logit(prior.float().clamp(.02, .98)) + alpha * delta


def probability(prior, delta, alpha):
    update = alpha * delta
    return torch.where(update == 0., prior, logits(prior, delta, alpha).sigmoid())


def prior_penalty(iou):
    return torch.where(iou >= .70, .02, .0001)


# 合併遮罩預測誤差及先驗約束，控制精修偏離初始遮罩的幅度。
def objective(x, truth, raw_delta, prior):
    delta = bounded(raw_delta)
    value = logits(prior, delta)
    pred, target = value.sigmoid().flatten(1), truth.flatten(1)
    mask = prior.flatten(1) >= .5
    foreground = target > .5
    iou = (mask & foreground).sum(1) / (mask | foreground).sum(1).clamp_min(1)
    overlap = (pred * target).sum(1)
    dice = (2. * overlap + 1.) / (pred.sum(1) + target.sum(1) + 1.)
    penalty = (prior_penalty(iou) * delta.square().flatten(1).mean(1)).mean()
    return .4 * F.binary_cross_entropy_with_logits(value, truth) + .6 * (1. - dice.mean()) + penalty


# 對稱視角的預測先轉回原方向，再與其他視角合併。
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


# 將多個分割成員的遮罩資訊整理為精修器的共識輸入。
def consensus(mean, maximum, votes):
    if votes == 1:
        return 0.
    a, b = mean >= .5, maximum >= .5
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def patch(rgb, b, a, triplet, box, size):
    return np.concatenate([crop(rgb, box, size, fill=114).transpose(2, 0, 1).astype(np.float32) / 255.,
                           np.stack([crop(p, box, size) for p in (b, a, *triplet)])])


def draw_source(rng, has_matches):
    draw = rng.random()
    if not has_matches or draw >= .60:
        return 'synthetic'
    return 'real' if draw < .30 else 'degraded'


def binary_iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


OPERATIONS = ('truncate', 'morph', 'affine', 'ellipse', 'blur')


def perturb(value, rng, operation, *, mild=False):
    support = value >= .5
    if not support.any():
        support = value > 0
    if not support.any():
        return value.copy()
    x0, y0, x1, y1 = mask_box(support)
    w, h = x1 - x0, y1 - y0
    if operation == 'truncate':
        keep = value.copy()
        axis = int(rng.integers(2))
        start, length = (y0, h) if axis == 0 else (x0, w)
        amount = max(1, round(length * rng.uniform(.15, .38 if mild else .60)))
        stop = start + length
        selected = slice(None, start + amount) if rng.random() < .5 else slice(stop - amount, None)
        if axis == 0:
            keep[selected] = 0.
        else:
            keep[:, selected] = 0.
        return keep
    if operation == 'morph':
        radius = max(1, min(7, round(min(w, h) * rng.uniform(.05, .12 if mild else .27))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        return (cv2.erode if rng.random() < .5 else cv2.dilate)(value, kernel)
    if operation == 'affine':
        strength = .035 if mild else .22
        matrix = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), 0.,
                                         rng.uniform(1. - strength, 1. + strength))
        matrix[:, 2] += rng.uniform(-strength, strength, 2) * np.array([w, h])
        return cv2.warpAffine(value, matrix, value.shape[::-1], flags=cv2.INTER_LINEAR)
    if operation == 'ellipse':
        return cv2.ellipse(np.zeros_like(value), ((x0 + x1) // 2, (y0 + y1) // 2),
                           (max(1, round(w * rng.uniform(.28, .64))),
                            max(1, round(h * rng.uniform(.28, .64)))),
                           float(rng.uniform(-20, 20)), 0, 360, .95, -1)
    assert operation == 'blur'
    return cv2.GaussianBlur(value, (0, 0), rng.uniform(.35, .65 if mild else 2.))


def fuse_members(values, scores):
    weights = scores / scores.sum()
    return np.stack([np.einsum('m,mhw->hw', weights, values), values.max(axis=0), values[scores.argmax()]])


def synthetic(mask, rng, *, healthy=None, long_side=160):
    """Simulate prototype downsampling, member error and confidence-weighted fusion."""
    shape = tuple(max(1, round(s * long_side / max(mask.shape))) for s in mask.shape)
    small = cv2.resize(mask.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
    threshold = min(.30, float(small.max()))
    small = (small >= threshold).astype(np.float32)
    healthy = rng.random() < .20 if healthy is None else healthy
    count = int(rng.integers(3, 5))
    scores = rng.uniform(.45, .95, count).astype(np.float32)
    # On very small instances the low-resolution grid can quantize away a
    # moderate change. Keep the closest candidate if no draw reaches the band.
    lo, hi = (.75, .95) if healthy else (.25, .70)
    best, distance = None, float('inf')
    for _ in range(4):
        values = []
        for _ in range(count):
            operations = ('affine', 'blur') if healthy else rng.choice(OPERATIONS, int(rng.integers(1, 4)), replace=False)
            value = small.copy()
            for operation in operations:
                value = perturb(value, rng, operation, mild=healthy)
            values.append(value * np.float32(rng.uniform(.85, .99)))
        triplet = fuse_members(np.stack(values), scores)
        iou = binary_iou(triplet[0] >= .5, small > .5)
        error = max(lo - iou, iou - hi, 0.)
        if error < distance:
            best, distance = triplet, error
        if not error:
            break
    return best


def degrade_real(triplet, rng, members):
    mean, maximum, seed = triplet
    choice = rng.choice(('missing', 'truncate', 'morph', 'affine'), p=(.30, .30, .20, .20))
    if choice == 'missing':
        missing = int(rng.integers(1, 3))
        return np.stack([mean * np.float32((members - missing) / members), maximum, seed])
    if choice == 'truncate':
        mean = perturb(mean, rng, 'truncate', mild=True)
        return np.stack([mean, maximum, seed])
    state = rng.bit_generator.state
    shifted = []
    for value in triplet:
        rng.bit_generator.state = state
        shifted.append(perturb(value, rng, choice, mild=True))
    new_mean, new_maximum, new_seed = shifted
    return np.stack([new_mean, np.maximum.reduce(shifted), new_seed])


def training_patch(rgb, b, a, target, triplet, name, size, rng):
    shape = rgb.shape[:2]
    native = [cv2.resize(p, shape[::-1], interpolation=cv2.INTER_LINEAR) for p in triplet]
    start = PRIORS[int(rng.choice(3, p=(.60, .25, .15)))]
    selected = base_prior(native, start)
    anchor = selected >= .5
    if not anchor.any() and selected.max() > 0.:
        anchor = selected >= .5 * selected.max()
    box = window(mask_box(anchor if anchor.any() else target))
    signals = patch(rgb, b, a, native, box, size)
    truth = crop(target.astype(np.float32), box, size, nearest=True)[None]
    signals, truth = geometric(signals, truth, name, rng)
    hsv = cv2.cvtColor(signals[:3].transpose(1, 2, 0), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-4., 4.)) % 360.
    hsv[..., 1:] = np.clip(hsv[..., 1:] * rng.uniform(.95, 1.05, 2), 0., 1.)
    signals[:3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).transpose(2, 0, 1)
    return signals, truth, np.ascontiguousarray(base_prior(signals[5:], start)[None])
