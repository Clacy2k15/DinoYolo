# D22b 的遮罩幾何、精修後保護規則，以及 D24 沿用的路線回放。
"""Stage A geometry, Stage B protection, and four frozen reference replays."""

from dataclasses import dataclass
from itertools import product
import time

import cv2
import numpy as np
import torch

from m2_d15_eval import count, metrics
from m2_d15_model import empty
from m2_d16_model import mask_box
from m2_d17_eval import timings
from m2_d19_eval import POLICIES, ground_truth
from m2_d21_model import scored, select_candidates, suppress
from m2_d22_eval import (M1, M2, REF, STEMS, Scene22, change_metrics, identity, members, mode,
                         pair_values, ref_shape, stem_of)
from m2_d22_refiner import restore, window
from m2_d22b_refiner import MAP_NAMES, base_prior, bounded, consensus, forward_views, patch
from m2_d5_yolo import matching, pair_geometry


MAIN = 'max_class_f1'
D22 = {'E2_M1_D22Ref': M1['E2'], 'E2_M2_D22Ref': M2['E2']}
V2 = tuple(f'{stem}_V2_{flavor}' for stem in STEMS for flavor in ('Refiner', 'Full'))
ROUTES = (*REF.values(), *D22, *V2)
PROTECTIONS = tuple(product(('orig', 'refined', 'avg'), ('none', '0.85', 'anchor_tau_iom')))


# 根據候選之間的重疊與分數計算應保留的索引。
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


def matrix_pairs(early, later):
    return [[float(early[g, p]), float(later[g, p])]
            for g, p in matching(np.maximum(early, later), threshold=1e-12)]


def aggregate_pairs(pairs):
    summary = change_metrics(pairs)
    summary['score_ema'] = summary['rescued'] - 1.5 * summary['broken']
    return summary


def geometry_stats(pairs):
    return [sum(before < .5 <= after for before, after in pairs),
            sum(before >= .5 > after for before, after in pairs),
            sum(after - before for before, after in pairs), len(pairs)]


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


class Evidence:
    """Compute exact native-mask IoU while touching only the changed ROI."""

    def __init__(self, prepared, truth):
        self.areas = np.count_nonzero(truth, axis=(1, 2))
        self.parts = []
        totals = []
        for original, box in zip(prepared.masks, prepared.boxes, strict=True):
            source, dest = box.slices(original.shape)
            gt = truth[:, source[0], source[1]]
            crop = original[source]
            area = np.count_nonzero(original)
            intersect = np.count_nonzero(truth & original, axis=(1, 2))
            outside = area - np.count_nonzero(crop)
            outside_intersect = intersect - np.count_nonzero(gt & crop, axis=(1, 2))
            self.parts.append((box.side, dest, gt, outside, outside_intersect))
            totals.append(intersect / np.maximum(self.areas + area - intersect, 1))
        self.initial = np.asarray(totals, dtype=np.float64).reshape(len(prepared.masks), len(truth)).T

    def matrices(self, probabilities, cutoffs):
        result = np.repeat(self.initial[None], len(cutoffs), axis=0)
        if not len(self.areas):
            return result
        for i, (p, (side, dest, gt, outside, outside_intersect)) in enumerate(zip(probabilities, self.parts, strict=True)):
            if p is None:
                continue
            native = cv2.resize(p, (side, side), interpolation=cv2.INTER_LINEAR)[dest]
            for j, threshold in enumerate(cutoffs):
                mask = native >= threshold
                area = outside + np.count_nonzero(mask)
                if area:
                    inter = outside_intersect + np.count_nonzero(gt & mask, axis=(1, 2))
                    result[j, :, i] = inter / np.maximum(self.areas + area - inter, 1)
        return result


def geometry_key(option):
    return option['aggregation'], option['tau_mask'], option['symtta']


class SceneV2(Scene22):
    def __init__(self, *args):
        super().__init__(*args)
        self.prepared = {}
        self.measure_roi = False
        self.roi_ms = 0.
        self.recomputed = False

    def roi_values(self, masks, boxes):
        if not self.measure_roi:
            return super().roi_values(masks, boxes)
        cached = len(self.visual)
        start = time.perf_counter()
        result = super().roi_values(masks, boxes)
        if len(self.visual) > cached:
            if self.models.device.type == 'cuda':
                torch.cuda.synchronize(self.models.device)
            self.roi_ms += (time.perf_counter() - start) * 1000.
            self.recomputed = True
        return result

    # 在單張影像上共用精修候選的遮罩和分類資料。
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
                                enabled=device.type == 'cuda'):
                raw = forward_views(model, x, ids, name, option['symtta'])
            residuals.append(bounded(raw)[:, 0].cpu().numpy())
        data = Prepared(masks, boxes, np.stack(priors), np.concatenate(residuals), np.asarray(agreements))
        self.prepared[key] = data
        return data

    # 套用精修後的重疊與分類保護規則，再形成最終候選。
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

    # 以各分支的遮罩共識建構精修輸入，依設定選擇對稱增強。
    def masks_v2(self, model, base, point, names, option):
        if not option['alpha']:
            return self.mask_source(names, point, base, option)[0]
        return self.prepare(model, base, point, names, option).apply(option)


def load_scene(models, row, scales, visual):
    bgr, items = models.load(row)
    truth = ground_truth(items, bgr.shape[:2])
    score, tokens, heat = models.router.gate_with_heat(np.ascontiguousarray(bgr[..., ::-1]))
    scene = SceneV2(models, bgr, tokens, heat, scales, visual) if score >= models.router.threshold else None
    return truth, score, scene


def stage_a_options(cfg, anchors, previous):
    options = {}
    for route in V2:
        stem, symtta = stem_of(route), route.endswith('Full')
        for policy in POLICIES:
            point = anchors[stem][policy]
            choices = [(ref_shape(point)['aggregation'], point['tau_mask'])]
            if symtta:
                agg = previous[M1[stem]][policy]
                choices = list(dict.fromkeys(choices + [(agg['aggregation'], agg['tau_mask'])]))
            options[route, policy] = [dict(aggregation=base, tau_mask=tau, symtta=symtta, alpha=alpha,
                                           gamma=gamma, tau_ref=cutoff)
                                      for (base, tau), alpha, gamma, cutoff in product(
                                          choices, cfg['alphas'], cfg['consensus_gammas'], cfg['tau_refs'])]
    return options


def trial_key(route, policy, i):
    return f'{route}/{policy}/{i}'


@torch.inference_mode()
def assess_row(models, row, scales, visual, fits, anchors, model, alphas):
    pairs = {str(alpha): [] for alpha in alphas}
    if row['status'] == 'OK':
        return dict(image_id=row['image_id'], pairs=pairs)
    truth, _, scene = load_scene(models, row, scales, visual)
    if scene is not None and len(truth[0]):
        for stem in STEMS:
            names, point = members(models.settings, stem), anchors[stem][MAIN]
            base, _ = scored(scene, names, point, fits[stem], row['group_id'])
            option = dict(ref_shape(point), symtta=False)
            trial = scene.prepare(model, base, point, names, option)
            evidence = Evidence(trial, truth[1])
            for alpha in alphas:
                iou, = evidence.matrices(trial.probabilities(alpha, 0.), (.5,))
                pairs[str(alpha)].extend(matrix_pairs(evidence.initial, iou))
    return dict(image_id=row['image_id'], pairs=pairs)


def evaluate_ema(rows, alphas):
    curves = {str(a): aggregate_pairs([pair for image in rows for pair in image['pairs'][str(a)]]) for a in alphas}
    best = max(alphas, key=lambda a: (curves[str(a)]['score_ema'], curves[str(a)]['mean_iou_delta'], -a))
    return dict(curves[str(best)], alpha=best, by_alpha=curves)


@torch.inference_mode()
def stage_a_row(models, row, scales, visual, fits, anchors, model, options):
    truth, score, scene = load_scene(models, row, scales, visual)
    cfg = models.settings
    result = dict(identity(row, cfg['fold'], truth, score, scene), modes={})
    bases = {}
    for (route, policy), choices in options.items():
        stem = stem_of(route)
        point, names = anchors[stem][policy], members(cfg, stem)
        if scene is not None:
            cache = (stem, policy)
            if cache not in bases:
                base, _ = scored(scene, names, point, fits[stem], row['group_id'])
                labels = scene.labels(base, [point['beta']])[0].tolist()
                reference, _ = pair_geometry(base, truth[1])
                bases[cache] = base, labels, reference
            base, labels, reference = bases[cache]
        by_geometry = {}
        for i, option in enumerate(choices):
            by_geometry.setdefault(geometry_key(option), []).append((i, option))
        for bucket in by_geometry.values():
            if scene is not None:
                prepared = scene.prepare(model, base, point, names, bucket[0][1])
                evidence = Evidence(prepared, truth[1])
            by_weight = {}
            for i, option in bucket:
                weight = (option['alpha'], option['gamma']) if option['alpha'] else (0., 0.)
                by_weight.setdefault(weight, []).append((i, option['tau_ref']))
            for (alpha, gamma), trials in by_weight.items():
                cutoffs = sorted({cutoff for _, cutoff in trials})
                if scene is not None:
                    matrices = evidence.matrices(prepared.probabilities(alpha, gamma), cutoffs)
                for i, cutoff in trials:
                    if scene is None:
                        counts = [0, 0, 0, len(truth[0])]
                        flip = [0, 0, 0., 0]
                    else:
                        matrix = matrices[cutoffs.index(cutoff)]
                        counts = [len(matching(matrix)), len(matching(matrix, result['gt_classes'], labels)),
                                  len(labels), len(truth[0])]
                        flip = geometry_stats(matrix_pairs(reference, matrix))
                    result['modes'][trial_key(route, policy, i)] = (*counts, *flip)
    return result


def lock_a(rows, options, cap):
    points = {}
    for (route, policy), choices in options.items():
        winner = None
        for i, option in enumerate(choices):
            key = trial_key(route, policy, i)
            tp, correct, proposed, gt, saved, broken, delta, pairs = np.sum([r['modes'][key] for r in rows], axis=0)
            summary = dict(class_f1=2. * correct / max(1., proposed + gt), fp=int(proposed - tp),
                           rescued=int(saved), broken=int(broken), mean_iou_delta=float(delta / max(1., pairs)))
            if policy == 'd10_fp_cap' and summary['fp'] > cap:
                continue
            rank = [summary['class_f1'], saved - 1.5 * broken, summary['mean_iou_delta'], -option['alpha'], option['gamma']]
            if winner is None or rank > winner['rank']:
                winner = dict(option, inner=summary, rank=list(map(float, rank)))
        assert winner is not None, (route, policy, 'Stage A')
        points.setdefault(route, {})[policy] = winner
    return points


@torch.inference_mode()
def stage_b_row(models, row, scales, visual, fits, anchors, model, points):
    truth, score, scene = load_scene(models, row, scales, visual)
    cfg = models.settings
    result = dict(identity(row, cfg['fold'], truth, score, scene), modes={})
    for route, options in points.items():
        stem = stem_of(route)
        names = members(cfg, stem)
        for policy, option in options.items():
            point = anchors[stem][policy]
            if scene is not None:
                base, _ = scored(scene, names, point, fits[stem], row['group_id'])
                masks = scene.masks_v2(model, base, point, names, option)
            for i, (cls, iom) in enumerate(PROTECTIONS):
                if scene is None:
                    pred = empty(truth[1].shape[1:], device=models.device)
                else:
                    pred = scene.protect(base, masks, point, cls, iom)
                result['modes'][trial_key(route, policy, i)] = mode(scene, pred, truth, point['beta'])
    return result


def lock_b(rows, points, cap):
    result = {}
    for route, options in points.items():
        for policy, option in options.items():
            winner = None
            for i, (cls, iom) in enumerate(PROTECTIONS):
                name = trial_key(route, policy, i)
                score = metrics(sum(count(row, name, 0, 0.) for row in rows))
                if policy == 'd10_fp_cap' and score['fp'] > cap:
                    continue
                rank = [score['class_f1'], score['localization_f1'], -score['fp'], -i]
                if winner is None or rank > winner['stage_b']['rank']:
                    winner = dict(option, cls_mode=cls, post_iom=iom, stage_b=dict(inner=score, rank=rank))
            assert winner is not None, (route, policy, 'Stage B')
            result.setdefault(route, {})[policy] = winner
    return result


def prediction(scene, base, point, names, route, model, previous_model, option, previous):
    if route in REF.values():
        return base
    if route in D22:
        return scene.apply(previous_model, base, point, names, previous, refine=D22[route] == M2['E2'])
    masks = scene.masks_v2(model, base, point, names, option)
    return scene.protect(base, masks, point, option['cls_mode'], option['post_iom'])


@torch.inference_mode()
def outer_row(models, row, scales, visual, fits, anchors, model, previous_model, selected, old):
    truth, score, scene = load_scene(models, row, scales, visual)
    cfg, bases, observed, raw_by_stem = models.settings, {}, {}, {}
    for route in ROUTES:
        stem = stem_of(route)
        names = members(cfg, stem)
        if stem not in raw_by_stem:
            raw_by_stem[stem] = (scene.raw_recall(names, truth[1]) if scene is not None and len(truth[0])
                                 else [0.] * len(truth[0]))
        for policy in POLICIES:
            point, cache = anchors[stem][policy], (stem, policy)
            if cache not in bases:
                bases[cache] = ((empty(truth[1].shape[1:], device=models.device), dict(triggered=False, rescued=False))
                                if scene is None else scored(scene, names, point, fits[stem]))
            base, trace = bases[cache]
            pred = base if scene is None else prediction(scene, base, point, names, route, model, previous_model,
                        selected.get(route, {}).get(policy), old.get(D22.get(route), {}).get(policy))
            pairs = pair_values(base, pred, truth) if scene is not None and route not in REF.values() else []
            observed[f'{route}/{policy}'] = mode(scene, pred, truth, point['beta'], changes=pairs,
                notes=dict(r1=trace, zoom=dict(triggered=False, added=0), raw_best=raw_by_stem[stem]))
    return dict(identity(row, cfg['fold'], truth, score, scene), modes=observed)


@torch.inference_mode()
def benchmark(models, rows, lookup, route, scales, visual, fits, point, model, previous_model, option, previous, stopped):
    cfg, stem, device = models.settings, stem_of(route), models.device
    names = members(cfg, stem)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def run(row):
        if stopped():
            raise InterruptedError('D22b paused during benchmarking')
        sync()
        start = time.perf_counter()
        bgr = models.read_image(row)
        score, tokens, heat = models.router.gate_with_heat(np.ascontiguousarray(bgr[..., ::-1]))
        sync()
        stage = (time.perf_counter() - start) * 1000.
        refiner = roi = 0.
        recomputed = False
        passed = score >= models.router.threshold
        assert passed == lookup[row['image_id']]
        if passed:
            scene = SceneV2(models, bgr, tokens, heat, scales, visual)
            pred, _ = scored(scene, names, point, fits[stem])
            scene.measure_roi = True
            if route in V2:
                sync()
                t = time.perf_counter()
                masks = scene.masks_v2(model, pred, point, names, option)
                sync()
                refiner = (time.perf_counter() - t) * 1000. if option['alpha'] and len(masks) else 0.
                pred = scene.protect(pred, masks, point, option['cls_mode'], option['post_iom'])
            elif route in D22:
                if previous['alpha'] and len(pred['scores']):
                    sync()
                    t = time.perf_counter()
                    masks, maps = scene.mask_source(names, point, pred, previous)
                    inputs = scene.refinement_inputs(previous_model, masks, maps)
                    masks = scene.refined_masks(inputs, masks, previous)
                    sync()
                    refiner = (time.perf_counter() - t) * 1000.
                    pred = scene.changed(pred, masks, point, classify=True)
                else:
                    pred = scene.apply(previous_model, pred, point, names, previous, refine=False)
            scene.labels(pred, [point['beta']])
            roi, recomputed = scene.roi_ms, scene.recomputed
        sync()
        return stage, (time.perf_counter() - start) * 1000., refiner, roi, recomputed

    rng = np.random.default_rng(1)
    samples = {}
    for passed, name in ((False, 'OK'), (True, 'NG')):
        pool = [row for row in rows if lookup[row['image_id']] == passed]
        samples[name] = [pool[i] for i in rng.choice(len(pool), cfg['benchmark_images_per_label'], replace=False)]
    for row in samples['NG'][:cfg['benchmark_warmup']]:
        run(row)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    result = {}
    for name, subset in samples.items():
        gate, total, refiner, roi, recomputed = zip(*(run(row) for row in subset), strict=True)
        result[name] = dict(stage1=timings(gate), pipeline=timings(total), refiner=timings(refiner),
                            roi_recompute=timings(roi), roi_recomputed_images=sum(recomputed),
                            image_ids=[r['image_id'] for r in subset])
    return dict(paths=result, peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                batch=1, warmup=cfg['benchmark_warmup'], independent_test_read=False)
