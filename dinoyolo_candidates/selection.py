"""Selected mask policies. All inputs are predictions or native image geometry."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Candidate, canvas, connected, decode, encode, inset, iou, isolated, project
from .local import LocalPrediction


@dataclass(frozen=True)
class Supplement:
    candidate: Candidate
    quality: float
    route: int


@dataclass(frozen=True)
class Review:
    candidate: Candidate
    quality: float
    agreement: float
    support: float
    empty: bool


@dataclass(frozen=True)
class Scene:
    shape: tuple
    heat: np.ndarray
    probabilities: np.ndarray
    votes: tuple
    supplements: tuple[Supplement, ...] = ()
    review: Review | None = None


@dataclass(frozen=True)
class Evidence:
    local: LocalPrediction
    peak: float
    scene_score: float
    quality: float
    agreement: float
    contour_score: float

    @property
    def scheduled(self):
        return self.quality < .8 or self.agreement < .8 or self.contour_score < .60

    @property
    def needs_zoom(self):
        return .25 <= self.quality < .5


def _prior(raw, boxes):
    l, t, r, b = boxes[-1]
    crop = raw[t:b, l:r]
    if crop.sum() != raw.sum():
        raise ValueError("incomplete crop")
    return crop


def _smooth(prior, scale, floor, cap):
    return cv2.GaussianBlur(prior.astype(np.float32), (0, 0), float(np.clip(
        scale*np.sqrt(prior.sum()), floor, cap)))


def _repair(candidate, raw, pred, votes):
    prior = _prior(raw, pred.boxes)
    masks, probs = pred.repair
    a, b = project(masks.astype(np.float32), pred.boxes)
    mean = .5*a + .5*b
    agreement = iou(mean >= .5, prior)
    scores = probs.mean(0)
    winner = int(scores.argmax())
    label = candidate.label
    if scores[winner] > .65 and (probs.argmax(1) == winner).all() and winner in votes:
        label = winner
    if agreement < .65 and iou(a >= .5, b >= .5) > .55:
        region = connected(.70*mean + .30*_smooth(prior, .06, 1, 10) >= .5, prior)
        if iou(prior, region) >= .30:
            raw = canvas(region, pred.boxes[-1], raw.shape)
    return label, raw, agreement < .65 or scores[candidate.label].item() < .40


def _contour(raw, pred):
    prior = _prior(raw, pred.boxes)
    masks, edges = pred.contour[:2]
    fields = list(project(masks.astype(np.float32), pred.boxes))
    weights = np.asarray([(iou(a >= .5, prior)+.1)**2 for a in fields])
    weights /= weights.sum()
    avg = np.average(fields, axis=0, weights=weights)
    agreement = iou(prior, avg >= .5)
    if .40 < agreement < .80 and iou(fields[0] >= .5, fields[1] >= .5) > .55:
        edges = list(project(edges.astype(np.float32), pred.boxes, -1.))
        boundary = np.clip(.5 + 1.6*np.average(edges, axis=0, weights=weights), 0, 1)
        region = connected(.38*_smooth(prior, .048, .9, 8) + .32*avg + .30*boundary >= .46, prior)
        if iou(prior, region) >= .45:
            raw = canvas(region, pred.boxes[-1], raw.shape)
    return raw, agreement


def prepare(scene, candidates, predictions):
    """Return pre-contour masks and ordered tentative masks with their evidence."""
    initial, tentative = [], []
    native = cv2.resize(scene.heat, scene.shape[::-1]) if candidates else None
    for c, pred, votes in zip(candidates, predictions, scene.votes, strict=True):
        raw = decode(c.png, scene.shape)
        label, mask, weak = _repair(c, raw, pred, votes)
        pixels = native[mask]
        peak = float(pixels.max())
        if weak and pixels.mean() < .15 and peak < .55:
            continue
        w = cv2.resize(mask.astype(np.float32), (49, 49), interpolation=cv2.INTER_AREA)
        score = (scene.probabilities*w[None]).sum((1, 2))/max(.0001, w.sum())
        initial.append(Candidate(label, c.png if mask is raw else encode(mask)))
        refined, agreement = _contour(mask, pred)
        _, _, probs, quality = pred.contour
        info = Evidence(pred, peak, float(score[label]), float(quality.mean()),
                        agreement, float(probs.mean(0)[label]))
        png = initial[-1].png if refined is mask else encode(refined)
        tentative.append((Candidate(label, png), info))

    best = max((x for x in scene.supplements if x.route <= 1 and x.quality >= .62),
               key=lambda x: x.quality, default=None)
    if best is not None:
        initial.append(best.candidate)
        tentative.append((best.candidate, None))
    return initial, tentative


def _supported(raw, pred):
    prior = _prior(raw, pred.boxes)
    m, d = pred.context[:2]
    mixed = .65*m.astype(np.float32) + .35*np.clip(.5+1.6*d.astype(np.float32), 0, 1)
    fields = list(project(mixed, pred.boxes))
    weights = np.array([(iou(prior, z >= .5)+.1)**2 for z in fields])
    return iou(prior, np.average(fields, axis=0, weights=weights) >= .5) >= .50


def finish(scene, tentative, zoom):
    """Join by first matching mask and label. Never accept a missing required review."""
    evidence = {}
    picked = []
    for j, (item, info) in enumerate(tentative):
        if info is not None:
            evidence.setdefault(item, info)
            if info.quality < .25:
                continue
            if info.needs_zoom:
                quality, support = zoom[j]
                if quality < .35 and support < .6:
                    continue
        picked.append(item)
    extra = scene.review
    if (extra and extra.quality >= (.72 if extra.empty else .83)
            and extra.agreement > .60 and extra.support > .50
            and isolated(decode(extra.candidate.png, scene.shape), (decode(c.png, scene.shape) for c in picked))):
        picked.append(extra.candidate)

    out = []
    for item in picked:
        info = evidence.get(item)
        raw = decode(item.png, scene.shape)
        if info is not None:
            local = float(info.local.context[2].mean(0)[item.label])
            if info.peak < .10 or (local + info.contour_score + info.scene_score)/3 < .10:
                continue
            if local < .20 and info.contour_score < .35 and not _supported(raw, info.local):
                continue
        out.append(Candidate(item.label, encode(inset(raw))))
    return picked, out
