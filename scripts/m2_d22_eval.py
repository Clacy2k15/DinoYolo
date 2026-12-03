# D22 的固定偵測回放、幾何消融及遮罩精修套用。
"""D22 geometry-only ablations, fixed detections and refiner application."""

from itertools import product
import time

import cv2
import numpy as np
import torch

from m2_d15_eval import count, key, metrics
from m2_d15_model import empty
from m2_d16_fusion import fuse
from m2_d16_model import mask_box
from m2_d17_eval import timings
from m2_d19_eval import POLICIES, ground_truth
from m2_d21_model import Scene, diagnostic, project, scored, select_candidates, suppress
from m2_d22_refiner import input_patch, probability, restore, window
from m2_d5_yolo import matching, pair_geometry


STEMS = ('B1', 'E2')
REF = {x: f'{x}_AB_Ref' for x in STEMS}
M1 = {x: f'{x}_M1_Agg' for x in STEMS}
M2 = {x: f'{x}_M2_Refiner' for x in STEMS}
M3 = {x: f'{x}_M3_AggRef' for x in STEMS}
ROUTES = tuple(REF.values()) + tuple(M1.values()) + tuple(M2.values()) + tuple(M3.values())


def stem_of(route):
    return route.split('_')[0]


# 依路線名稱找出對應的凍結分割成員。
def members(cfg, stem):
    return cfg['routes'][f'{stem}_Ref']


def variants(cfg, base, stage):
    if stage == 'M1':
        options = [dict(aggregation=method, tau_mask=cutoff, alpha=0., tau_ref=.5)
                   for method, cutoff in product(cfg['aggregations'], cfg['mask_thresholds'])]
        return sorted(options, key=lambda option: option != ref_shape(base))
    return [dict(base, alpha=alpha, tau_ref=cutoff)
            for alpha, cutoff in product(cfg['alphas'], cfg['tau_refs']) if alpha or cutoff == .5]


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

    def refinement_inputs(self, model, masks, maps):
        if not len(masks):
            return []
        if self.heat_native is None:
            self.heat_native = [cv2.resize(v, self.shape[::-1], interpolation=cv2.INTER_LINEAR) for v in (self.b, self.a)]
        b, a = self.heat_native
        size = self.cfg['refiner_size']
        boxes = [window(mask_box(mask)) for mask in masks]
        priors, residuals = [], []
        for start in range(0, len(boxes), 16):
            patches = np.stack([input_patch(self.rgb, b, a, cv2.resize(prior, self.shape[::-1], interpolation=cv2.INTER_LINEAR),
                               box, size) for box, prior in zip(boxes[start:start + 16], maps[start:start + 16], strict=True)])
            x = torch.from_numpy(patches).to(self.models.device, memory_format=torch.channels_last)
            ids = torch.full((len(x),), self.product, device=self.models.device, dtype=torch.long)
            with torch.autocast(self.models.device.type, dtype=torch.bfloat16, enabled=self.models.device.type == 'cuda'):
                delta = model(x, ids)
            priors.append(x[:, 5:6].contiguous())
            residuals.append(delta.float())
        return torch.cat(priors), torch.cat(residuals), boxes

    def refined_masks(self, inputs, masks, option):
        if not len(masks) or not option['alpha']:
            return masks
        prior, delta, boxes = inputs
        probs = probability(prior, delta, option['alpha'])[:, 0].cpu().numpy()
        nonzero = delta.flatten(1).ne(0).any(1).cpu().numpy()
        return np.stack([restore(p, box, original, option['tau_ref']) if changed else original
                         for p, box, original, changed in zip(probs, boxes, masks, nonzero, strict=True)])

    def changed(self, base, masks, point, *, classify):
        indices = np.asarray(sorted(suppress(masks, base['scores'], point['tau_iom'])), dtype=int)
        pred = select_candidates(base, indices, base['scores'])
        chosen = masks[indices]
        boxes = [mask_box(mask) for mask in chosen]
        pred['boxes'] = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        pred['masks'] = torch.from_numpy(np.ascontiguousarray(chosen)).to(self.models.device)
        if classify:
            roi, _ = self.roi_values(chosen, boxes)
            pred['roi'] = np.asarray(roi).reshape(-1, len(self.table))
        return pred

    def apply(self, model, base, point, names, option, *, refine):
        masks, maps = self.mask_source(names, point, base, option)
        baseline = option['aggregation'] == 'weighted_mean' and option['tau_mask'] == point['tau_mask']
        if baseline and not option['alpha']:
            return base
        inputs = self.refinement_inputs(model, masks, maps) if option['alpha'] else []
        return self.changed(base, self.refined_masks(inputs, masks, option), point,
                            classify=refine and bool(option['alpha']))


@torch.inference_mode()
def load_scene(models, row, scales, visual):
    bgr, items = models.load(row)
    truth = ground_truth(items, bgr.shape[:2])
    score, tokens, heat = models.router.gate_with_heat(np.ascontiguousarray(bgr[..., ::-1]))
    scene = Scene22(models, bgr, tokens, heat, scales, visual) if score >= models.router.threshold else None
    return truth, score, scene


def ref_shape(point):
    return dict(aggregation='weighted_mean', tau_mask=point['tau_mask'], alpha=0., tau_ref=.5)


def shape_key(option):
    return '/'.join(str(option[k]) for k in ('aggregation', 'tau_mask', 'alpha', 'tau_ref'))


# 從配對結果整理遮罩形狀的比較數值。
def pair_values(before, after, truth):
    early, _ = pair_geometry(before, truth[1])
    late, _ = pair_geometry(after, truth[1])
    positions = {gid: column for column, gid in enumerate(before['cluster_id'])}
    aligned = np.zeros_like(early)
    for column, gid in enumerate(after['cluster_id']):
        aligned[:, positions[gid]] = late[:, column]
    # Assign one common GT/detection pair before testing the IoU threshold.
    pairs = matching(np.maximum(early, aligned), threshold=1e-12)
    return [[float(early[g, p]), float(aligned[g, p])] for g, p in pairs]


def change_metrics(pairs):
    values = np.asarray(pairs, dtype=np.float64).reshape(-1, 2)
    if not len(values):
        return dict(rescued=0, broken=0, near_miss_rescued=0, mean_iou_delta=0.,
                    before_mean=0., after_mean=0., before_median=0., after_median=0., pairs=0)
    before, after = values.T
    saved = (before < .5) & (after >= .5)
    return dict(rescued=int(saved.sum()), broken=int(((before >= .5) & (after < .5)).sum()),
                near_miss_rescued=int((saved & (before >= .3)).sum()), mean_iou_delta=float((after - before).mean()),
                before_mean=float(before.mean()), after_mean=float(after.mean()),
                before_median=float(np.median(before)), after_median=float(np.median(after)), pairs=len(values))


def mode(scene, pred, truth, beta, *, notes=None, changes=None):
    iou, _ = pair_geometry(pred, truth[1])
    labels = scene.labels(pred, [beta])[0] if scene is not None else pred['classes']
    payload = dict(scores=pred['scores'].tolist(), labels=[labels.tolist()], iou=iou.tolist())
    if notes is not None:
        payload.update(boxes=pred['boxes'].tolist(), iom=diagnostic(pred, truth), r1=notes['r1'], zoom=notes['zoom'],
                       raw_best=notes['raw_best'], pairs=changes or [])
    return payload


def identity(row, fold, truth, score, scene):
    data = {k: row[k] for k in ('image_id', 'group_id', 'category', 'status')}
    gt = truth[0]
    area = np.prod(truth[1].shape[1:])
    return dict(data, fold=fold, gate_score=score, gate_ng=scene is not None,
                product=scene.product if scene else None, gt_classes=[item['class_id'] for item in gt],
                gt_count=len(gt), tiny=[int(item['area_pixels'] * 1000 <= area) for item in gt],
                independent_test_read=False)


@torch.inference_mode()
def assess_row(models, row, scales, visual, fits, anchors, model):
    truth, _, scene = load_scene(models, row, scales, visual)
    cfg, pairs = models.settings, []
    if scene is not None and len(truth[0]):
        for stem in STEMS:
            names = members(cfg, stem)
            point = anchors[stem]['max_class_f1']
            base, _ = scored(scene, names, point, fits[stem], row['group_id'])
            option = dict(ref_shape(point), alpha=1., tau_ref=.5)
            changed = scene.apply(model, base, point, names, option, refine=False)
            pairs.extend(pair_values(base, changed, truth))
    return dict(image_id=row['image_id'], pairs=pairs)


@torch.inference_mode()
def grid_row(models, row, scales, visual, fits, anchors, model, options):
    truth, score, scene = load_scene(models, row, scales, visual)
    cfg, observed = models.settings, {}
    for (route, policy), choices in options.items():
        stem = stem_of(route)
        names, point = members(cfg, stem), anchors[stem][policy]
        if scene is not None:
            base, _ = scored(scene, names, point, fits[stem], row['group_id'])
            masks, inputs = {}, {}
        for option in choices:
            if scene is None:
                pred = empty(truth[1].shape[1:], device=models.device)
            else:
                geometry = option['aggregation'], option['tau_mask']
                if geometry not in masks:
                    masks[geometry] = scene.mask_source(names, point, base, option)
                prior, maps = masks[geometry]
                if option['alpha'] and geometry not in inputs:
                    inputs[geometry] = scene.refinement_inputs(model, prior, maps)
                if option == ref_shape(point):
                    pred = base
                else:
                    modified = scene.refined_masks(inputs.get(geometry), prior, option)
                    pred = scene.changed(base, modified, point, classify=bool(option['alpha']))
            observed[f'{route}/{policy}/{shape_key(option)}'] = mode(scene, pred, truth, point['beta'])
    return dict(identity(row, cfg['fold'], truth, score, scene), modes=observed)


def lock(rows, options, cap):
    result = {}
    for (route, policy), choices in options.items():
        leading = None
        for option in choices:
            name = f'{route}/{policy}/{shape_key(option)}'
            score = metrics(sum(count(row, name, 0, 0.) for row in rows))
            if policy == 'd10_fp_cap' and score['fp'] > cap:
                continue
            rank = [*key(score), -option['alpha']]
            if leading is None or rank > leading['rank']:
                leading = dict(option, inner=score, rank=rank)
        assert leading is not None, (route, policy)
        result.setdefault(route, {})[policy] = leading
    return result


# 以已鎖定的路線回放外折並記錄遮罩變化。
@torch.inference_mode()
def outer_row(models, row, scales, visual, fits, anchors, model, selected):
    truth, score, scene = load_scene(models, row, scales, visual)
    cfg = models.settings
    bases, observed, raw_by_stem = {}, {}, {}
    for route in ROUTES:
        stem = stem_of(route)
        names = members(cfg, stem)
        if stem not in raw_by_stem:
            raw_by_stem[stem] = (scene.raw_recall(names, truth[1]) if scene is not None and len(truth[0])
                                 else [0.] * len(truth[0]))
        raw = raw_by_stem[stem]
        for policy in POLICIES:
            point = anchors[stem][policy]
            cache = stem, policy
            if cache not in bases:
                if scene is None:
                    base = empty(truth[1].shape[1:], device=models.device)
                    trace = dict(triggered=False, rescued=False)
                else:
                    base, trace = scored(scene, names, point, fits[stem])
                bases[cache] = base, trace
            base, trace = bases[cache]
            pred, pairs = base, []
            if scene is not None and route != REF[stem]:
                pred = scene.apply(model, base, point, names, selected[route][policy], refine=route != M1[stem])
                pairs = pair_values(base, pred, truth)
            observed[f'{route}/{policy}'] = mode(scene, pred, truth, point['beta'],
                       notes=dict(r1=trace, zoom=dict(triggered=False, added=0), raw_best=raw), changes=pairs)
    return dict(identity(row, cfg['fold'], truth, score, scene), modes=observed)


@torch.inference_mode()
def benchmark(models, rows, lookup, route, scales, visual, fits, anchor, model, option, stopped):
    cfg, stem = models.settings, stem_of(route)
    names = members(cfg, stem)
    device = models.device

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def run(row):
        if stopped():
            raise InterruptedError('D22 paused during benchmarking')
        sync()
        start = time.perf_counter()
        bgr = models.read_image(row)
        score, tokens, heat = models.router.gate_with_heat(np.ascontiguousarray(bgr[..., ::-1]))
        sync()
        stage1_ms = (time.perf_counter() - start) * 1000.
        refiner_ms = None
        passed = score >= models.router.threshold
        assert passed == lookup[row['image_id']]
        if passed:
            how = Scene if route == REF[stem] else Scene22
            scene = how(models, bgr, tokens, heat, scales, visual)
            base, _ = scored(scene, names, anchor, fits[stem])
            prediction = base
            if route != REF[stem]:
                if option['alpha'] and len(base['scores']):
                    sync()
                    ref_start = time.perf_counter()
                    masks, maps = scene.mask_source(names, anchor, base, option)
                    inputs = scene.refinement_inputs(model, masks, maps)
                    masks = scene.refined_masks(inputs, masks, option)
                    sync()
                    refiner_ms = (time.perf_counter() - ref_start) * 1000.
                    prediction = scene.changed(base, masks, anchor, classify=True)
                else:
                    prediction = scene.apply(model, base, anchor, names, option, refine=False)
            scene.labels(prediction, [anchor['beta']])
        sync()
        return stage1_ms, (time.perf_counter() - start) * 1000., refiner_ms

    rng = np.random.default_rng(1)
    samples = {}
    for passed, name in ((False, 'OK'), (True, 'NG')):
        pool = [r for r in rows if lookup[r['image_id']] == passed]
        samples[name] = [pool[i] for i in rng.choice(len(pool), cfg['benchmark_images_per_label'], replace=False)]
    for row in samples['NG'][:cfg['benchmark_warmup']]:
        run(row)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    result = {}
    for name, subset in samples.items():
        gate, total, refiner = zip(*(run(r) for r in subset), strict=True)
        result[name] = dict(stage1=timings(gate), pipeline=timings(total),
                            refiner=timings([value for value in refiner if value is not None]),
                            image_ids=[r['image_id'] for r in subset])
    return dict(paths=result, peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                batch=1, warmup=cfg['benchmark_warmup'], independent_test_read=False)
