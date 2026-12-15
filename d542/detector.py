"""Fixed E2 segmentation. Inference only, three routed members and a foreground expert."""
from dataclasses import dataclass, field
from types import SimpleNamespace
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import ops, nms

from dinoyolo_candidates import Candidate, encode
from .gate import Reconstruction, verified
from .numeric import load_heads
from .refinement import Prepared, window, MAP_NAMES, consensus, patch, base_prior, forward_views, bounded, RefinerV2


class Adapter(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.down = nn.Conv2d(channels, width, 1)
        self.up = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.silu(self.down(x)))


class Member:
    def __init__(self, data, state, adapters, foreground):
        self.foreground = foreground
        self.parent = SegmentationModel(copy.deepcopy(data["architecture"]), ch=3, nc=1 if foreground else 69, verbose=False)
        first = self.parent.model[0]
        conv = first.conv
        first.conv = nn.Conv2d(4,conv.out_channels,conv.kernel_size,conv.stride,conv.padding,
                               groups=conv.groups,bias=conv.bias is not None)
        self.parent.yaml["channels"] = 4
        self.head = self.parent.model[-1]
        self.head.end2end = False
        self.parent.load_state_dict(state)
        self.parent.to(DEVICE).requires_grad_(False).eval()
        width = data["settings"]["adapter"]["width"] if foreground else data["adapter_width"]
        self.shared = nn.ModuleList([Adapter(h[-1].in_channels,width) for h in self.head.cv3])
        self.shared.load_state_dict(adapters)
        self.shared.to(DEVICE).requires_grad_(False).eval()
        # These convolutions run only under BF16 autocast. Leave BN statistics
        # and the box decoder in their original precision.
        for model in (self.parent,self.shared):
            for layer in model.modules():
                if isinstance(layer,nn.Conv2d):
                    layer.to(FAST_DTYPE)
        self.weights = []
        if not foreground:
            for table in data["tables"]:
                ids = torch.tensor(table,device=DEVICE)
                self.weights.append([(h[-1].weight.index_select(0,ids),h[-1].bias.index_select(0,ids))
                                     for h in self.head.cv3])

    def frozen(self, images):
        saved = []
        x = images
        for layer in self.parent.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.parent.save else None)
        feats = [x if j == -1 else saved[j] for j in self.head.f]
        count = len(images)
        head = self.head
        boxes = torch.cat([branch(feat).reshape(count, 4 * head.reg_max, -1)
                           for branch, feat in zip(head.cv2, feats)], dim=-1)
        masks = torch.cat([branch(feat).reshape(count, head.nm, -1)
                           for branch, feat in zip(head.cv4, feats)], dim=-1)
        proto = head.proto(feats)
        if isinstance(proto, tuple):
            proto = proto[0]
        towers = [branch[:-1](feat) for branch, feat in zip(head.cv3, feats)]
        return dict(boxes=boxes, mask_coefficient=masks, proto=proto, feats=feats, towers=towers)

    def decode(self, image, product):
        values,protos = self.decode_batch(image,product)
        return values,protos[0]

    def decode_batch(self, image, product):
        with autocast_context():
            raw = self.frozen(image)
            towers = [op(t) for op,t in zip(self.shared,raw["towers"],strict=True)]
            if self.foreground:
                scores = [h[-1](v).flatten(2) for h,v in zip(self.head.cv3,towers,strict=True)]
            else:
                scores = [F.conv2d(v,w,b).flatten(2) for v,(w,b) in zip(towers,self.weights[product],strict=True)]
            values = torch.cat([self.head._get_decode_boxes(raw),torch.cat(scores,-1).sigmoid(),raw["mask_coefficient"]],1)
        return values.float(),raw["proto"].float()


def geometry(height,width,size=1024):
    ratio=min(size/height,size/width)
    new_h,new_w=round(height*ratio),round(width*ratio)
    top,left=round((size-new_h)/2-.1),round((size-new_w)/2-.1)
    return new_h,new_w,top,left,ratio

def tensor_sample(image, heat, size, flip=False):
    height, width = image.shape[:2]
    nh, nw, top, left, _ = geometry(height, width, size)
    rgb = np.full((size, size, 3), 114, dtype=np.uint8)
    rgb[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., ::-1]
    rgb = rgb.transpose(2, 0, 1).astype(np.float32) / 255.
    amap = np.zeros((size, size), dtype=np.float32)
    amap[top:top + nh, left:left + nw] = cv2.resize(heat, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tensor = np.concatenate((rgb, amap[None]))
    return torch.from_numpy(tensor[..., ::-1].copy() if flip else tensor)

def continuous_candidates(raw, proto, shape, width, floor, long_side, *, size=1024):
    picked, indexes = nms.non_max_suppression(raw.clone(), floor, .6, agnostic=True, max_det=300,
                                              nc=width, max_time_img=60., end2end=False, return_idxs=True)
    rows = picked[0]
    grid = tuple(max(1, round(s * long_side / max(shape))) for s in shape)
    if not len(rows):
        return dict(scores=[], class_probs=[], mask_probs=[])
    native = ops.scale_boxes((size, size), rows[:, :4].clone(), shape)
    boxes = native * native.new_tensor([grid[1]/shape[1], grid[0]/shape[0]] * 2)
    probabilities = raw[0, 4:4+width, indexes[0].reshape(-1).long()].T
    probabilities /= probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
    channels, ph, pw = proto.shape
    masks = []
    for start in range(0, len(rows), 24):
        logits = (rows[start:start+24, 6:] @ proto.reshape(channels, -1)).reshape(1, -1, ph, pw)
        scaled = ops.scale_masks(logits, grid)[0].sigmoid_()
        masks.extend(ops.crop_mask(scaled, boxes[start:start+len(scaled)]).cpu().numpy())
    return dict(scores=rows[:, 4].cpu().numpy(), class_probs=probabilities.cpu().numpy(), mask_probs=masks)


def mask_box(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    return [x, y, x+w, y+h]

def crops(rgb, mask, box, scales):
    x0, y0, x1, y1 = box
    height, width = rgb.shape[:2]
    w, h = x1-x0, y1-y0
    area = np.count_nonzero(mask)
    geometry = [math.log(area/(height*width)+1e-7), math.log(w/width+1e-6), math.log(h/height+1e-6),
                math.log((w+1)/(h+1)), area/(w*h+1e-6)]
    values = []
    for minimum, factor in scales:
        side = max(minimum, math.ceil(factor*max(w, h)))
        x, y = math.floor((x0+x1-side)/2), math.floor((y0+y1-side)/2)
        sx0, sy0, sx1, sy1 = max(0,x), max(0,y), min(width,x+side), min(height,y+side)
        dest = (slice(sy0-y,sy1-y), slice(sx0-x,sx1-x))
        canvas = np.full((side,side,3),114,dtype=np.uint8)
        guide = np.zeros((side,side),dtype=np.float32)
        canvas[dest] = rgb[sy0:sy1, sx0:sx1]
        guide[dest] = mask[sy0:sy1, sx0:sx1]
        values.append((cv2.resize(canvas,(224,224)), cv2.resize(guide,(14,14),interpolation=cv2.INTER_AREA).ravel()))
    return values, geometry

class Roi:
    def __init__(self, encoder, data, heads):
        self.encoder = encoder
        self.config = data["encoder"]
        self.settings = data["roi"]
        self.tables = data["tables"]
        self.models = heads["roi_v2"]

    @torch.inference_mode()
    def features(self, examples):
        vectors = []
        limit = self.settings['roi_batch_limit'] // 2
        device = next(self.encoder.parameters()).device
        mean = torch.tensor(self.config['normalize_mean'], device=device)[None,:,None,None]
        std = torch.tensor(self.config['normalize_std'], device=device)[None,:,None,None]
        for start in range(0,len(examples),limit):
            batch = examples[start:start+limit]
            images, masks = zip(*(pair for scales,_ in batch for pair in scales))
            data = torch.as_tensor(np.stack(images), device=device).permute(0,3,1,2).float()/255.
            weights = torch.as_tensor(np.stack(masks), device=device)
            with torch.autocast(device.type, dtype=getattr(self, 'inference_dtype', torch.bfloat16),
                                enabled=FAST_DTYPE == torch.bfloat16):
                layers = self.encoder._get_intermediate_layers_not_chunked((data-mean)/std,n=self.settings['roi_layers'])
            values = []
            for tokens in layers:
                cls = tokens[:,0].float()
                patches = tokens[:,1+self.encoder.n_storage_tokens:].float()
                pooled = (patches*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-12)
                values.extend((F.normalize(cls),F.normalize(pooled)))
            visual = torch.cat(values,dim=1).reshape(len(batch),2,3072).mean(1).cpu().numpy()
            vectors.append(np.column_stack((visual,np.asarray([g for _,g in batch],dtype=np.float32))))
        return np.concatenate(vectors) if vectors else np.empty((0,3077),dtype=np.float32)

    def example(self, rgb, mask, box):
        return crops(rgb, mask, box, self.settings['roi_scales'])

    def blend(self, product, predictions, roi, beta):
        if not len(predictions['scores']) or beta == 0.:
            return predictions['classes']
        a = np.log(np.clip(predictions['class_probs'],1e-12,1.))
        b = np.log(np.clip(roi,1e-12,1.))
        return np.asarray(self.tables[product])[(a*(1-beta)+b*beta).argmax(axis=1)]


def mask_iou(a, b):
    intersection = np.count_nonzero(a & b)
    return intersection / max(np.count_nonzero(a | b), 1)


@dataclass
class Cluster:
    total: float
    pixels: np.ndarray
    classes: np.ndarray
    fallback: np.ndarray
    members: set = field(default_factory=set)
    seed_pixels: np.ndarray | None = None
    max_pixels: np.ndarray | None = None
    cached: tuple | None = None

    def representative(self):
        if self.cached is None:
            mask = self.pixels >= self.total * .5
            if not mask.any():
                mask = self.fallback
            self.cached = (mask, np.count_nonzero(mask))
        return self.cached


def fuse(predictions, weights, threshold, *, mask_variants=False):
    """Each input holds scores, class_probs and bounded continuous mask_probs."""
    proposals = sorted((-float(score) * weights[member], member, index)
                       for member, pred in enumerate(predictions)
                       for index, score in enumerate(pred['scores']))
    clusters = []
    for negative, member, index in proposals:
        weight = -negative
        data = predictions[member]
        pixels = data['mask_probs'][index]
        mask = pixels >= .5
        area = np.count_nonzero(mask)
        if not area:
            continue
        classes = data['class_probs'][index]
        eligible = []
        for i,c in enumerate(clusters):
            if member in c.members:
                continue
            other,size = c.representative()
            # Even full containment cannot reach the clustering IoU.
            if min(area,size)/max(area,size) < threshold:
                continue
            inter = np.count_nonzero(mask & other)
            eligible.append((inter/(area+size-inter),-i))
        overlap, position = max(eligible, default=(0., 0))
        if overlap >= threshold:
            result = clusters[-position]
            result.cached = None
            result.total += weight
            result.pixels += weight * pixels
            result.classes += weight * classes
            result.members.add(member)
            if mask_variants:
                np.maximum(result.max_pixels, pixels, out=result.max_pixels)
        else:
            seed = pixels if mask_variants else None
            clusters.append(Cluster(weight, weight * pixels, weight * classes, mask, {member},
                                    seed, pixels.copy() if mask_variants else None))
    denominator = sum(weights)
    output = []
    for c in clusters:
        mean = c.pixels / c.total
        base = (c.total / denominator, mean, c.classes / c.total, c.fallback, len(c.members))
        if mask_variants:
            base += ({'weighted_mean': mean, 'best_member': c.seed_pixels, 'max_member': c.max_pixels,
                      'mean_max_half': .5 * mean + .5 * c.max_pixels},)
        output.append(base)
    return output

def overlap(a, b):
    intersection = np.count_nonzero(a & b)
    if not intersection:
        return 0., 0.
    x,y = np.count_nonzero(a),np.count_nonzero(b)
    return intersection / (x+y-intersection), intersection / min(x,y)


def suppress(masks, scores, cutoff):
    if cutoff > 1.:
        return list(range(len(scores)))
    keep = []
    for j in sorted(range(len(scores)), key=lambda j: (-scores[j], j)):
        if all(overlap(masks[j], masks[i])[1] < cutoff for i in keep):
            keep.append(j)
    return keep


def project(pixels, fallback, shape, threshold, window=None):
    h, w = shape
    if window is not None:
        raise ValueError("Only full-frame E2 is supported")
    native = cv2.resize(pixels, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = native >= threshold
    if not mask.any():
        mask = cv2.resize(fallback.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask, pixels

def features(mask, probability, a, b, score, votes, members, logit):
    assert mask.any() and mask.shape == probability.shape == a.shape == b.shape
    area = int(mask.sum())
    radius = max(4, round(.15 * np.sqrt(area)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    ring = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) & ~mask
    av, bv = a[mask], b[mask]
    a_mean, b_mean = av.mean(), bv.mean()
    return [float(value) for value in (b_mean, np.quantile(bv, .9), bv.max(),
            b_mean - (b[ring].mean() if ring.any() else 0.), a_mean, np.quantile(av, .9),
            a_mean - (a[ring].mean() if ring.any() else 0.), probability[mask].mean(),
            np.log(area / mask.size + 1e-7), np.log(np.clip(score, 1e-4, 1.)), votes / members, logit)]


def fused_score(score, probability, gamma):
    score = np.asarray(score, dtype=np.float64)
    if gamma == 0.:
        return score
    return score ** (1. - gamma) * np.asarray(probability) ** gamma


def normalize(heat, scale):
    heat = np.maximum(heat, np.float32(0))
    return heat / (heat + np.float32(scale))

class Image:
    def __init__(self, models, bgr, features):
        self.models, self.image, self.features = models, bgr, features
        self.settings, self.device = models.settings, models.device
        self.rgb = np.ascontiguousarray(bgr[..., ::-1])
        self.shape = bgr.shape[:2]
        self.inputs, self.raw, self.proposals, self.fused = {}, {}, {}, {}
        self.heat = None

    def route(self, kind):
        if kind not in self.inputs:
            product_id = self.models.route(self.features, kind)
            if self.heat is None:
                self.heat = self.models.raw_heat(self.features)
            heat = self.models.normalize_heat(self.heat, product_id)
            value = tensor_sample(self.image, heat, self.settings['size'])[None].to(self.device)
            self.inputs[kind] = value, product_id
        return self.inputs[kind]

    def dense(self, member):
        if member not in self.raw:
            value, product_id = self.route('d5' if member in ('Raw', 'L1', 'L1S') else 'anchor')
            self.raw[member] = self.models.dense(member, value, product_id), product_id
        return self.raw[member]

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

    def views(self, members, flip, window=None):
        if flip or window is not None:
            raise ValueError("unexpected E2 operating point")
        result = []
        for name in members:
            foreground = name == "L1S"
            raw, _ = self.anchor.dense(name)
            pred = continuous_candidates(*raw, self.shape, 1 if foreground else len(self.table),
                                         self.cfg["floor_member"], self.cfg["long_side"], size=self.cfg["size"])
            if foreground:
                pred["class_probs"] = [np.zeros(len(self.table),dtype=np.float32) for _ in pred["scores"]]
            result.append(pred)
        return result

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

    def candidates(self, members, point, window=None, *, physical=False, need_labels=True):
        key = tuple(members), point['cluster_iou'], point['tau_mask'], point['tau_iom'], point.get('flip', False), window, physical, need_labels
        if key in self.rendered:
            return self.rendered[key]
        groups, views = self.groups(members, point, window)
        scores, masks, probabilities, distributions, counts, identifiers = [], [], [], [], [], []
        for group_id, (score, pixels, distribution, fallback, votes) in enumerate(groups):
            # Local suppression is descending in score. Lower scores cannot
            # suppress a survivor when there is no rescore or fallback.
            if (not need_labels and not physical and point.get("fallback_threshold") is None
                    and score < point["threshold"]):
                continue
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
        if physical or need_labels:
            roi, real = self.roi_values(chosen, boxes)
        else:
            # The local window uses only geometry and detector probabilities.
            # Its final label will be computed in full-frame coordinates.
            roi = np.zeros((len(chosen),len(self.table)), dtype=np.float32)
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

def required_votes(point, views, settings):
    if 'vote_rule' in point:
        assert views in (3, 6)
        return settings['vote_rules'][point['vote_rule']][int(views == 6)]
    return point['min_votes']

def select_candidates(value, indexes, score):
    return {key: item[indexes] for key, item in value.items() if key != 'feature'} | {'scores': score[indexes]}


def scored(scene, members, point, fit=None, group=None, *, need_labels=True):
    gamma = point.get('gamma', 0.)
    pred = scene.candidates(members, point, physical=gamma > 0., need_labels=need_labels)
    adjusted = fused_score(pred['scores'], fit.predict(pred['feature'], group) if gamma else [], gamma)
    _, views = scene.groups(members, point)
    minimum = required_votes(point, views, scene.cfg)
    idx = np.flatnonzero((pred['votes'] >= minimum) & (adjusted >= point['threshold']))
    fallback = point.get('fallback_threshold')
    triggered = fallback is not None and not len(idx)
    if triggered and len(adjusted) and adjusted.max() >= fallback:
        idx = np.asarray([adjusted.argmax()])
    return select_candidates(pred, idx, adjusted), {'triggered': triggered, 'rescued': bool(triggered and len(idx))}

class Scene22(Scene):
    capture_groups = True

    def __init__(self, *args):
        super().__init__(*args)
        self.mask_groups = {}
        self.heat_native = None

    def clusters(self, names, point):
        assert not point.get('flip', False)
        key = tuple(names), point['cluster_iou']
        if key not in self.mask_groups:
            predictions = self.views(names, False)
            self.mask_groups[key] = fuse(predictions, [1.] * len(predictions), point['cluster_iou'], mask_variants=True)
        return self.mask_groups[key]

    def groups(self, members, point, window=None):
        assert window is None
        key = tuple(members), point['cluster_iou']
        if key not in self.grouped:
            values = []
            for score, pixels, distribution, fallback, votes, _ in self.clusters(members, point):
                if members[-1] == 'L1S' and distribution.any():
                    distribution = distribution / distribution.sum()
                values.append((score, pixels, distribution, fallback, votes))
            self.grouped[key] = values, len(members)
        return self.grouped[key]

    def mask_source(self, names, point, base, option):
        clusters = self.clusters(names, point)
        maps = [clusters[i][5][option['aggregation']] for i in base['cluster_id']]
        if option['aggregation'] == 'weighted_mean' and option['tau_mask'] == point['tau_mask']:
            return base['masks'].cpu().numpy(), maps
        masks = []
        for i, pixels, original in zip(base['cluster_id'], maps, base['masks'].cpu().numpy(), strict=True):
            mask, _ = project(pixels, clusters[i][3], self.shape, option['tau_mask'])
            masks.append(mask if mask.any() else original)
        return np.asarray(masks, dtype=bool).reshape(-1, *self.shape), maps

def protection_indices(masks, scores, point, iom):
    if iom == 'none':
        return np.arange(len(scores), dtype=int)
    assert iom in ('0.85', 'anchor_tau_iom')
    cutoff = .85 if iom == '0.85' else point['tau_iom']
    return np.asarray(sorted(suppress(masks, scores, cutoff)), dtype=int)


def class_probabilities(original, refined, flavor):
    if flavor == 'orig':
        return original
    if flavor == 'refined':
        return refined
    assert flavor == 'avg'
    return .5 * original + .5 * refined

def geometry_key(option):
    return option['aggregation'], option['tau_mask'], option['symtta']


class SceneV2(Scene22):
    def __init__(self, *args):
        super().__init__(*args)
        self.prepared = {}

    def prepare(self, model, base, point, names, option):
        key = (tuple(names), point['cluster_iou'], point['tau_mask'], tuple(base['cluster_id']), geometry_key(option))
        if key in self.prepared:
            return self.prepared[key]
        masks, _ = self.mask_source(names, point, base, option)
        boxes = [window(mask_box(mask)) for mask in masks]
        if not boxes:
            return Prepared(masks, boxes, np.empty((0,)), np.empty((0,)), np.empty((0,)))
        if self.heat_native is None:
            self.heat_native = [cv2.resize(v, self.shape[::-1], interpolation=cv2.INTER_LINEAR) for v in (self.b, self.a)]
        b, a = self.heat_native
        clusters = self.clusters(names, point)
        device = self.models.device
        priors, residuals, agreements = [], [], []
        name = self.models.router.names[self.product]
        for start in range(0, len(boxes), 16):
            patches = []
            for i, box in enumerate(boxes[start:start + 16], start):
                cluster = clusters[base['cluster_id'][i]]
                maps = [cluster[5][key] for key in MAP_NAMES]
                native = [cv2.resize(p, self.shape[::-1], interpolation=cv2.INTER_LINEAR) for p in maps]
                agreements.append(consensus(native[0], native[1], cluster[4]))
                x = patch(self.rgb, b, a, native, box, self.cfg['refiner_size'])
                patches.append(x)
                priors.append(base_prior(x[5:], option['aggregation']))
            x = torch.from_numpy(np.stack(patches)).to(device, memory_format=torch.channels_last)
            ids = torch.full((len(x),), self.product, device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=getattr(model, 'inference_dtype', torch.bfloat16),
                                enabled=FAST_DTYPE == torch.bfloat16):
                raw = forward_views(model, x, ids, name, option['symtta'])
            residuals.append(bounded(raw)[:, 0].cpu().numpy())
        data = Prepared(masks, boxes, np.stack(priors), np.concatenate(residuals), np.asarray(agreements))
        self.prepared[key] = data
        return data

    def protect(self, base, masks, point, cls, iom):
        indices = protection_indices(masks, base['scores'], point, iom)
        chosen = masks[indices]
        pred = select_candidates(base, indices, base['scores'])
        boxes = [mask_box(mask) for mask in chosen]
        pred['boxes'] = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        pred['masks'] = torch.from_numpy(np.ascontiguousarray(chosen)).to(self.models.device)
        if cls != 'orig' and len(chosen):
            refined, _ = self.roi_values(chosen, boxes)
            pred['roi'] = class_probabilities(pred['roi'], np.asarray(refined), cls)
        return pred

    def masks_v2(self, model, base, point, names, option):
        if not option['alpha']:
            return self.mask_source(names, point, base, option)[0]
        return self.prepare(model, base, point, names, option).apply(option)


class Verifier:
    def __init__(self, head):
        self.head = head

    def predict(self, x, group=None):
        return self.head.predict_proba(x)[:,1] if len(x) else np.empty(0)


class Detector:
    """One E2 model set. The caller provides Stage 1 tokens and the first heatmap."""
    def __init__(self, directory, fold, encoder):
        root = Path(directory)/"detector"/f"F{fold}"
        hashes = json.loads((root/"manifest.json").read_bytes())
        def state(name):
            return verified(root,name,hashes[name])
        for name in ("runtime.json","heads.json","heads.npz"):
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(name)
        data = json.loads((root/"runtime.json").read_bytes())
        self.device = DEVICE
        self.settings = data["settings"]
        self.router = SimpleNamespace(names=data["products"])
        self.scales = data["A_normalization"]
        self.b_scale = data["B_normalization"]
        self.point = data["point"]
        self.option = data["option"]
        self.names = data["members"]
        self.labels = data["class_names"]
        heads,_ = load_heads(root)
        self.visual = heads["visual"]
        self.fit = Verifier(heads["E2_verifier"][0])
        self.roi = Roi(encoder,data,heads)
        self.heat = Reconstruction(data["encoder"])
        self.heat.load_state_dict(state("B.pt"))
        self.heat.to(DEVICE).requires_grad_(False).eval()
        self.routes = {}
        for kind, name in (("d5","d5_head.pt"),("anchor","p1.pt")):
            head = nn.Linear(768,len(data["products"]))
            head.load_state_dict(state(name))
            self.routes[kind] = head.to(DEVICE).requires_grad_(False).eval()
        self.members = {}
        for name in self.names:
            foreground = name=="L1S"
            base = "L1.pt" if foreground else name+".pt"
            adapter = "S_L1.pt" if foreground else "S_"+name[-1]+".pt"
            self.members[name] = Member(data,state(base),state(adapter),foreground)
        self.refiner = RefinerV2(self.settings)
        self.refiner.load_state_dict(state("refiner.pt"))
        self.refiner.to(DEVICE,memory_format=torch.channels_last).eval().requires_grad_(False)

    def route(self, tokens, kind):
        return int(self.routes[kind](tokens[:,-1,0].float()).argmax(1).item())

    def raw_heat(self, tokens):
        return self.heat(tokens).cpu().numpy().clip(min=0.)

    def normalize_heat(self, heat, product):
        return heat/(heat+np.float32(self.b_scale[self.router.names[product]]))

    def dense(self, name, value, product):
        return self.members[name].decode(value, product)

    @torch.inference_mode()
    def predict(self, image, tokens, heat):
        return self.detect_scored(image,tokens,heat)[0]

    @torch.inference_mode()
    def detect_scored(self, image, tokens, heat):
        return self.detect_scene(image,tokens,heat)[0]

    @torch.inference_mode()
    def detect_scene(self, image, tokens, heat):
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[...,::-1])
        scene = SceneV2(self,bgr,tokens,heat,self.scales,self.visual)
        if "L1S" in self.names:
            scene.anchor.route("d5")
        base,_ = scored(scene,self.names,self.point,self.fit)
        masks = scene.masks_v2(self.refiner,base,self.point,self.names,self.option)
        pred = scene.protect(base,masks,self.point,self.option["cls_mode"],self.option["post_iom"])
        labels = scene.labels(pred,[self.point["beta"]])[0]
        candidates = [Candidate(int(label),encode(mask)) for label,mask in
                      zip(labels,pred["masks"].cpu().numpy(),strict=True)]
        return (candidates,list(map(float,pred["scores"])),list(map(int,scene.table))),scene,pred
