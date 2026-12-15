"""Three-view mask fusion, suppression and optional rescue."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Candidate, canvas, connected, decode, encode, iou, isolated, project


@dataclass(frozen=True)
class View:
    box: tuple
    mask: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class Proposal:
    candidate: Candidate
    views: tuple[View, View, View]
    # Auxiliary ensemble scores are only necessary when proposals compete.
    auxiliary: tuple = ()


def _strength(features, label):
    pair, support, original, top, _, winner = features
    return .4*pair + .35*support + .25*(top if winner == label else original)


def _merge(proposal, shape, compete, need_anchor):
    src = proposal.candidate
    raw = decode(src.png, shape)
    boxes = [v.box for v in proposal.views]
    if len(boxes) != 3:
        raise ValueError("expected three views")
    l, t, r, b = boxes[-1]
    prior = raw[t:b, l:r]
    if prior.sum() != raw.sum():
        raise ValueError("incomplete proposal")
    probs = []
    for view in proposal.views:
        x, y, u, v = view.box
        w = cv2.resize(raw[y:v, x:u].astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA)
        probs.append((view.probabilities*w[None]).sum((1, 2))/max(1.e-8, w.sum()))
    scores = np.mean(probs, axis=0)
    best = int(scores.argmax())
    votes = np.count_nonzero(np.argmax(probs, axis=1) == best)
    label = src.label
    if votes >= 2 and scores[best] >= .55 and scores[best]-scores[label] > .35:
        label = best

    fields = list(project((v.mask for v in proposal.views), boxes))
    pair = float(np.mean([iou(fields[j] > .5, fields[(j+1)%3] > .5) for j in range(3)]))
    mean = np.mean(fields, axis=0) if compete or need_anchor else None
    rank = 0.
    if compete:
        features = pair, iou(prior, mean > .5), float(scores[src.label]), float(scores[best]), votes, best
        rank = _strength(features, label) + _strength(proposal.auxiliary, label)
    if pair < .25:
        return label, raw, raw, rank

    smooth = cv2.GaussianBlur(prior.astype(np.float32), (0, 0), float(np.clip(.055*np.sqrt(prior.sum()), 1, 9)))
    def refine(field):
        selected = connected(.65*field + .35*smooth >= .5, prior)
        return raw if iou(prior, selected) < .35 else canvas(selected, boxes[-1], shape)

    weights = (np.array([iou(prior, a >= .5) for a in fields]) + .10)**2
    weights /= weights.sum()
    mask = refine(np.average(fields, axis=0, weights=weights))
    return label, mask, refine(mean) if need_anchor else None, rank


def _retain(options, ranked, index, limit):
    kept = []
    for j in ranked:
        a = options[j][index]
        for i in kept:
            b = options[i][index]
            overlap = np.count_nonzero(a & b)
            if overlap >= .5*np.count_nonzero(a | b) or overlap >= limit*min(a.sum(), b.sum()):
                break
        else:
            kept.append(j)
    return kept


def fuse(shape, proposals, rescue=None):
    """Accept active proposals in original order and optional (quality, Candidate)."""
    eligible = rescue is not None and rescue[0] >= .80
    compete = len(proposals) > 1
    options = [_merge(p, shape, compete, eligible and compete) for p in proposals]
    ranked = sorted(range(len(options)), key=lambda j: -options[j][3])
    kept = _retain(options, ranked, 1, .60)
    result = [Candidate(options[j][0], encode(options[j][1])) for j in sorted(kept)]
    if eligible:
        # A rescue must survive both the anchor-based and the final suppression paths.
        checks = set(kept)
        if compete:
            checks.update(_retain(options, ranked, 2, .75))
        if isolated(decode(rescue[1].png, shape), (options[j][1] for j in checks)):
            result.append(rescue[1])
    return result
