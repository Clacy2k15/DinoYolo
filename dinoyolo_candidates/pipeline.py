"""Ordered candidate batch inference with bounded local encoding."""
from collections import defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch.nn import functional as F

from .geometry import Candidate, box, decode, iou, project
from .local import encode_views, roi
from .selection import Scene, prepare, finish


@dataclass(frozen=True)
class Frame:
    candidates: tuple[Candidate, ...]
    scene: Scene


@dataclass(frozen=True)
class Result:
    initial: list[Candidate]
    reviewed: list[Candidate]
    final: list[Candidate]
    zoom: dict


def _slots(prepared):
    """Count original slots for batch-width compatibility without evaluating unused ones."""
    slots = []
    for k, (scene, _, tentative) in prepared.items():
        for j, (item, info) in enumerate(tentative):
            if info is None or info.scheduled:
                slots.append((k, j, item) if info and info.needs_zoom else None)
        extra = scene.review
        if extra and extra.quality >= (.65 if extra.empty else .80):
            slots.append(None)
    return slots


def _zoom(models, prepared, read_image):
    slots = _slots(prepared)
    groups = defaultdict(list)
    packed = defaultdict(list)
    for i, entry in enumerate(slots):
        if entry is None:
            continue
        k, j, item = entry
        shape = prepared[k][0].shape
        rects = [box(item.png, shape, scale) for scale in (1.65, 2.75, 4.4)]
        for s, rect in enumerate(rects):
            position = 3*i+s
            width = min(8, 3*len(slots)-position//8*8)
            groups[width].append((i, s, rect))

    for width, requests in groups.items():
        for a in range(0, len(requests), width):
            batch = requests[a:a+width]
            images, masks, pairs = {}, {}, []
            for i, _, rect in batch:
                k, j, item = slots[i]
                if k not in images:
                    images[k] = read_image(k)
                if i not in masks:
                    masks[i] = decode(item.png, prepared[k][0].shape)
                pairs.append(roi(images[k], masks[i], rect, models.transform))
            pixels, hints = zip(*(pairs + [pairs[-1]]*(width-len(pairs))))
            x = torch.stack(pixels).to(DEVICE)
            z = encode_views(models.encoder, x).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
            hint = F.avg_pool2d(torch.stack(hints)[:, None].to(DEVICE), 5, 1, 2)
            with autocast_context():
                m, d, _, q = models.heads["contour"](z, F.avg_pool2d(x, 4), hint)
            mix = (.55*m + .45*(.5+1.6*d).clamp(0, 1))[:, 0].half().cpu().numpy()
            quality = q.sigmoid().cpu().numpy()
            for n, (i, s, rect) in enumerate(batch):
                packed[i].append((s, rect, mix[n], quality[n]))

    scores = defaultdict(dict)
    for i, views in packed.items():
        k, j, item = slots[i]
        _, boxes, maps, values = zip(*sorted(views))
        confidence = float(np.mean(values))
        support = None
        if confidence < .35:
            l, t, r, b = boxes[-1]
            prior = decode(item.png, prepared[k][0].shape)[t:b, l:r]
            fields = project((m.astype(np.float32) for m in maps), boxes)
            support = float(np.mean([iou(prior, z >= .5) for z in fields]))
        scores[k][j] = (confidence, support)
    return scores


@torch.inference_mode()
def infer(frames, read_image, models, *, widths=None, workers=5):
    """Run on ordered, forwarded frames from one model set. Keys are opaque handles.

    read_image(key) returns a PIL RGB image. Optional widths reproduce the original
    encoder minibatch widths. For fresh inputs the encoder uses width eight.
    """
    jobs = [(k, c) for k, frame in frames.items() for c in frame.candidates]
    prepared = {}
    with ThreadPoolExecutor(workers) as pool:
        stream = models.predict(jobs, read_image, pool, widths=widths)
        for k, frame in frames.items():
            local = [next(stream) for _ in frame.candidates]
            initial, tentative = prepare(frame.scene, frame.candidates, local)
            prepared[k] = frame.scene, initial, tentative
    scores = _zoom(models, prepared, read_image)
    result = {}
    for k, (scene, initial, tentative) in prepared.items():
        picked, final = finish(scene, tentative, scores[k])
        result[k] = Result(initial, picked, final, scores[k])
    return result
