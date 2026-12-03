# D21 的凍結候選、原圖幾何、局部放大救援與批次翻轉推論。
"""Frozen per-image candidates, native geometry, residual zoom and batched flip."""

import hashlib

import cv2
import numpy as np
import torch

from m2_d15_eval import image_record
from m2_d16_model import continuous_candidates, mask_box
from m2_d17_geometry import reflect, restore_mask, unflip, zoom_box
from m2_d17_geometry import votes as required_votes
from m2_d18_eval import mask_groups
from m2_d19_data import tensor_sample
from m2_d19_eval import Image, ground_truth
from m2_d5_yolo import pair_geometry
from m2_d21_verify import features, fused_score, normalize


def overlap(a, b):
    intersection = np.count_nonzero(a & b)
    return intersection / max(1, np.count_nonzero(a | b)), intersection / max(1, min(a.sum(), b.sum()))


def suppress(masks, scores, cutoff):
    if cutoff > 1.:
        return list(range(len(scores)))
    keep = []
    for j in sorted(range(len(scores)), key=lambda j: (-scores[j], j)):
        if all(overlap(masks[j], masks[i])[1] < cutoff for i in keep):
            keep.append(j)
    return keep


# 將候選遮罩和座標從分支視角映回原圖。
def project(pixels, fallback, shape, threshold, window=None):
    h, w = shape
    if window is not None:
        x0, y0, x1, y1 = window
        w, h = x1 - x0, y1 - y0
    native = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = native >= threshold
    if not mask.any():
        mask = cv2.resize(fallback.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if window is None:
        return mask, pixels
    native = restore_mask(native, window, shape)
    grid = tuple(max(1, round(s * max(pixels.shape) / max(shape))) for s in shape)
    return restore_mask(mask, window, shape), cv2.resize(native, grid[::-1], interpolation=cv2.INTER_LINEAR)


def residual(heat, masks, shape):
    h, w = shape
    remaining = heat.copy()
    if len(masks):
        occupied = np.logical_or.reduce(masks)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
        expanded = cv2.dilate(occupied.astype(np.uint8), kernel)
        cover = cv2.resize(expanded, heat.shape[::-1], interpolation=cv2.INTER_AREA) > 0
        remaining[cover] = 0.
    smooth = cv2.blur(remaining, (3, 3), borderType=cv2.BORDER_REPLICATE)
    if len(masks):
        smooth[cover] = 0.
    y, x = np.unravel_index(smooth.argmax(), heat.shape)
    # Use the same bounded original-space crop rule as D17.
    point = np.zeros((h, w), dtype=np.uint8)
    point[min(h - 1, int((y + .5) * h / heat.shape[0])),
          min(w - 1, int((x + .5) * w / heat.shape[1]))] = 1
    return float(smooth[y, x]), zoom_box(point)


def disjoint(mask, masks):
    return all(iou < .20 and iom < .50 for iou, iom in (overlap(mask, other) for other in masks))


def flatten_modes(row, truth, observed):
    result = image_record(row, truth, {k: (p, labels) for k, (p, labels, _) in observed.items()})
    for name, (pred, _, extra) in observed.items():
        mode = result['modes'][name]
        mode['boxes'] = pred['boxes'].tolist()
        mode.update(extra)
    return result


def diagnostic(pred, truth):
    masks = truth[1]
    iou, coverage = pair_geometry(pred, masks)
    gt_area = np.asarray([mask.sum() for mask in masks])
    pred_area = pred['masks'].flatten(1).sum(1).cpu().numpy()
    intersection = coverage * gt_area[:, None]
    iom = intersection / np.maximum(1, np.minimum(gt_area[:, None], pred_area[None, :]))
    return iom.tolist()


@torch.inference_mode()
def batched_b0(model, batch, product, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        raw = model.frozen(batch)
        scores = model.logits(raw['towers'], product, 'S').sigmoid()
        values = torch.cat((model.head._get_decode_boxes(raw), scores, raw['mask_coefficient']), 1)
    return values.float(), raw['proto'].float()


# 在同一張影像內共用路由、視角、候選群和 ROI 分數。
class Scene:
    capture_groups = False

    def __init__(self, models, bgr, tokens, heat, scales, visual):
        self.models, self.cfg = models, models.settings
        self.anchor = Image(models, bgr, tokens)
        self.rgb, self.shape = self.anchor.rgb, bgr.shape[:2]
        self.anchor.route('anchor')
        self.product = self.anchor.route('anchor')[1]
        self.table = np.asarray(models.roi.tables[self.product])
        self.a = normalize(heat, scales[models.router.names[self.product]])
        self.b = models.normalize_heat(self.anchor.heat, self.product)
        self.vision = visual
        self.proposals, self.grouped, self.rendered, self.visual, self.heat_grids = {}, {}, {}, {}, {}

    def dense(self, member, pair, window=None):
        key = member, pair, window
        if key in self.proposals:
            return self.proposals[key]
        height, width = self.shape
        boxes = (0, 0, width, height) if window is None else window
        x0, y0, x1, y1 = boxes
        shape = (y1 - y0, x1 - x0)
        adapted = member == 'L1S'
        kind = 'd5' if adapted else 'anchor'
        _, pid = self.anchor.route(kind)
        opts = dict(width=1 if adapted else len(self.table), floor=self.cfg['floor_member'],
                    long_side=self.cfg['long_side'], size=self.cfg['size'])
        if not pair and window is None:
            raw, _ = self.anchor.dense(member)
            result = [continuous_candidates(*raw, shape, **opts)]
        else:
            heat = self.models.normalize_heat(self.anchor.heat, pid)
            crop = self.anchor.image
            if window is not None:
                crop = crop[y0:y1, x0:x1]
                heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
            pair_inputs = [tensor_sample(crop, heat, self.cfg['size'])]
            if pair:
                assert not adapted
                pair_inputs.append(tensor_sample(reflect(crop), reflect(heat), self.cfg['size']))
            batch = torch.stack(pair_inputs).to(self.models.device)
            if pair:
                raw, proto = batched_b0(self.models.members[member], batch, pid, self.models.device)
                result = [continuous_candidates(raw[:1], proto[0], shape, **opts),
                          unflip(continuous_candidates(raw[1:], proto[1], shape, **opts))]
            else:
                result = [continuous_candidates(*self.models.dense(member, batch, pid), shape, **opts)]
        if adapted:
            result[0]['class_probs'] = [np.zeros(len(self.table), dtype=np.float32) for _ in result[0]['scores']]
        self.proposals[key] = result
        return result

    def views(self, members, flip, window=None):
        pair = flip and self.models.router.names[self.product] not in self.cfg['tta_excluded']
        return [view for member in members for view in self.dense(member, pair, window)]

    def groups(self, members, point, window=None):
        flip = point.get('flip', False) and window is None
        key = tuple(members), point['cluster_iou'], flip, window
        if key not in self.grouped:
            views = self.views(members, flip, window)
            self.grouped[key] = mask_groups(views, members[-1] == 'L1S', point['cluster_iou']), len(views)
        return self.grouped[key]

    def roi_values(self, masks, boxes):
        keys, pending = [], {}
        for mask, box in zip(masks, boxes, strict=True):
            key = hashlib.sha256(np.packbits(mask)).digest()
            keys.append(key)
            if key not in self.visual and key not in pending:
                pending[key] = self.models.roi.example(self.rgb, mask, box)
        if pending:
            vectors = self.models.roi.features(list(pending.values()))
            roi = self.models.roi.models[self.product].predict_proba(vectors) if len(self.table) > 1 else np.ones((len(vectors), 1))
            real = self.vision[self.product].decision_function(vectors[:, :3072])
            self.visual.update({key: (p, d) for key, p, d in zip(pending, roi, real, strict=True)})
        return ([self.visual[k][0] for k in keys], [self.visual[k][1] for k in keys])

    def candidates(self, members, point, window=None, *, physical=False):
        key = tuple(members), point['cluster_iou'], point['tau_mask'], point['tau_iom'], point.get('flip', False), window, physical
        if key in self.rendered:
            return self.rendered[key]
        groups, views = self.groups(members, point, window)
        scores, masks, probabilities, distributions, counts, identifiers = [], [], [], [], [], []
        for group_id, (score, pixels, distribution, fallback, votes) in enumerate(groups):
            mask, prob = project(pixels, fallback, self.shape, point['tau_mask'], window)
            if mask.any():
                masks.append(mask)
                scores.append(score)
                probabilities.append(prob)
                distributions.append(distribution)
                counts.append(votes)
                identifiers.append(group_id)
        keep = suppress(masks, scores, point['tau_iom'])
        chosen = [masks[i] for i in keep]
        boxes = [mask_box(mask) for mask in chosen]
        roi, real = self.roi_values(chosen, boxes)
        raw = np.asarray([distributions[i] for i in keep]).reshape(len(keep), len(self.table))
        x = []
        if physical:
            for index, mask, logit in zip(keep, chosen, real, strict=True):
                prob = probabilities[index]
                if window is not None:
                    grid = tuple(max(1, round(s * self.cfg['long_side'] / max(self.shape))) for s in self.shape)
                    prob = cv2.resize(prob, grid[::-1], interpolation=cv2.INTER_LINEAR)
                shape = prob.shape
                compact = cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_AREA).astype(bool)
                if not compact.any():
                    compact = cv2.resize(mask.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA) > 0
                if shape not in self.heat_grids:
                    self.heat_grids[shape] = [cv2.resize(heat, shape[::-1], interpolation=cv2.INTER_LINEAR) for heat in (self.a, self.b)]
                a, b = self.heat_grids[shape]
                x.append(features(compact, prob, a, b, scores[index], counts[index], views, logit))
        value = dict(scores=np.asarray([scores[i] for i in keep], dtype=np.float64),
                     boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                     masks=torch.as_tensor(np.asarray(chosen, dtype=bool).reshape(-1, *self.shape), device=self.models.device),
                     class_probs=raw, classes=self.table[raw.argmax(1)], votes=np.asarray([counts[i] for i in keep]),
                     roi=np.asarray(roi).reshape(-1, len(self.table)), feature=np.asarray(x).reshape(-1, 12))
        if self.capture_groups:
            value['cluster_id'] = np.asarray([identifiers[i] for i in keep], dtype=np.int64)
        # Retain compact ROI feature identities across geometry sweeps, not all native masks.
        if len(self.rendered) >= 4:
            self.rendered.clear()
        self.rendered[key] = value
        return value

    def labels(self, pred, betas):
        known = pred['class_probs'].sum(1) > 0.
        result = []
        for beta in betas:
            label = self.models.roi.blend(self.product, pred, pred['roi'], beta).copy()
            label[~known] = self.table[pred['roi'][~known].argmax(1)]
            result.append(label)
        return result

    def raw_recall(self, members, truth, flip=False):
        masks = []
        for view in self.views(members, flip):
            for probability in view['mask_probs']:
                mask, _ = project(probability, probability >= .5, self.shape, .5)
                if mask.any():
                    masks.append(mask)
        tensor = torch.as_tensor(np.asarray(masks, dtype=bool).reshape(-1, *self.shape), device=self.models.device)
        matrix, _ = pair_geometry({'scores': masks, 'masks': tensor}, truth)
        return np.max(matrix, axis=1, initial=0.).tolist()


def select_candidates(value, indexes, score):
    return {key: item[indexes] for key, item in value.items() if key != 'feature'} | {'scores': score[indexes]}


# 依固定操作點處理候選，將可用的基本偵測及救援資訊回傳。
def scored(scene, members, point, fit=None, group=None):
    gamma = point.get('gamma', 0.)
    pred = scene.candidates(members, point, physical=gamma > 0.)
    adjusted = fused_score(pred['scores'], fit.predict(pred['feature'], group) if gamma else [], gamma)
    _, views = scene.groups(members, point)
    minimum = required_votes(point, views, scene.cfg)
    idx = np.flatnonzero((pred['votes'] >= minimum) & (adjusted >= point['threshold']))
    fallback = point.get('fallback_threshold')
    triggered = fallback is not None and not len(idx)
    if triggered and len(adjusted) and adjusted.max() >= fallback:
        idx = np.asarray([adjusted.argmax()])
    return select_candidates(pred, idx, adjusted), {'triggered': triggered, 'rescued': bool(triggered and len(idx))}


def zoom_candidates(scene, members, point, base, fit, group, window):
    pred = scene.candidates(members, point, window, physical=True)
    usable = base['masks'].cpu().numpy()
    raw = pred['masks'].cpu().numpy()
    score = fused_score(pred['scores'], fit.predict(pred['feature'], group), point['zoom_gamma'])
    indices = [i for i in sorted(range(len(score)), key=lambda i: (-score[i], i)) if disjoint(raw[i], usable)][:2]
    return select_candidates(pred, np.asarray(indices, dtype=int), score)


def append(base, extra):
    fields = {'scores', 'boxes', 'masks', 'class_probs', 'classes', 'votes', 'roi'}
    return {name: (torch.cat((base[name], extra[name])) if torch.is_tensor(base[name])
                   else np.concatenate((base[name], extra[name]))) for name in fields}
