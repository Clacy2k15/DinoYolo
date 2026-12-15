"""Binary masks in native image coordinates. Rectangles use exclusive right and bottom."""
import base64
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    label: int
    png: tuple

    @classmethod
    def read(cls, value):
        return cls(int(value["label"]), tuple(value["png"]))

    def record(self):
        return {"label": self.label, "png": list(self.png)}


def encode(mask):
    src = mask.astype(np.uint8, copy=False)
    x, y, w, h = cv2.boundingRect(src)
    if not w or not h:
        raise ValueError("empty candidate")
    ok, data = cv2.imencode(".png", src[y:y+h, x:x+w])
    if not ok:
        raise ValueError("cannot encode mask")
    return x, y, x+w, y+h, base64.b64encode(data).decode("ascii")


def decode(png, shape):
    x, y, u, v, data = png
    h, w = shape
    if not (0 <= x < u <= w and 0 <= y < v <= h):
        raise ValueError("mask outside image")
    buf = np.frombuffer(base64.b64decode(data, validate=True), np.uint8)
    crop = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if crop is None or crop.shape != (v-y, u-x) or crop.max() != 1:
        raise ValueError("invalid binary mask")
    out = np.zeros(shape, bool)
    out[y:v, x:u] = crop
    return out


def box(png, shape, scale):
    x, y, u, v = png[:4]
    h, w = shape
    side = min(min(h, w), max(round(min(h, w)*.15), round(max(u-x, v-y)*scale)))
    left = max(0, min(w-side, round((x+u-side)/2)))
    top = max(0, min(h-side, round((y+v-side)/2)))
    return left, top, left+side, top+side


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def isolated(mask, others):
    area = np.count_nonzero(mask)
    for other in others:
        overlap = np.count_nonzero(mask & other)
        if overlap >= .50*min(area, np.count_nonzero(other)) or overlap >= .20*np.count_nonzero(mask | other):
            return False
    return True


def connected(binary, prior):
    n, labels = cv2.connectedComponents(binary.astype(np.uint8))
    support = np.bincount(labels[prior], minlength=n)
    keep = support >= max(1, .025*np.count_nonzero(prior))
    keep[0] = False
    return keep[labels]


def project(fields, boxes, fill=0.):
    """Project smaller views into the largest view without extrapolation."""
    l, t, r, b = boxes[-1]
    for field, (x, y, u, v) in zip(fields, boxes, strict=True):
        if not (l <= x < u <= r and t <= y < v <= b):
            raise ValueError("non-nested views")
        out = np.full((b-t, r-l), fill, np.float32)
        out[y-t:v-t, x-l:u-l] = cv2.resize(field, (u-x, v-y))
        yield out


def canvas(region, rect, shape):
    l, t, r, b = rect
    out = np.zeros(shape, bool)
    out[t:b, l:r] = region
    return out


def inset(mask):
    src = mask.astype(np.uint8)
    area = int(src.sum())
    radius = float(np.clip(.012*np.sqrt(area), 1, 6))
    x, y, w, h = cv2.boundingRect(src)
    region = np.s_[max(0, y-1):y+h+1, max(0, x-1):x+w+1]
    inner = cv2.distanceTransform(src[region], cv2.DIST_L2, 5) > radius
    if int(inner.sum()) < .55*area:
        return mask
    out = np.zeros_like(mask)
    out[region] = inner
    return out
