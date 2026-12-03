# D18 的異質遮罩融合、內折選點和批次大小為一的凍結回放。
"""Inner-only operating points, heterogeneous Mask-WBF and frozen batch-one replay."""

from itertools import product
import pickle
import time

import numpy as np
import torch

import m2_d11_run as common
from m2_d15_eval import count, image_record, key, metrics
from m2_d15_model import build as old_build, decode, empty
from m2_d15_signals import cache, letterbox, tensor_image, truth
from m2_d16_eval import POLICIES, subset, sweep, threshold_floor
from m2_d16_fusion import fuse
from m2_d16_model import RoiV2, continuous_candidates, fused_native, routed_candidates
from m2_d17_eval import choose_rescue, timings
from m2_d17_model import Router
from m2_d18_model import candidate, classification
from m2_d18_stage import HOT, META
from m2_d8_model import RoutedModel
import m2_d5_yolo as yolo


R0 = 'R0_D16_E1_ROIv2'
B1 = 'B1_E1_ROIv2_R1'
B2 = 'B2_B0_s1_ROIv2'
E1_R0 = 'E1_B0_3seed_ROIv2'
A2_B2 = 'A2_B0_Y1_ROIv2'
REF = {R0: E1_R0, B2: A2_B2}
AGNOSTIC = 'class_agnostic'


# 集中保存單折候選路線用到的模型和已鎖定的設定。
class FoldModels:
    def __init__(self, fold, base, source, frozen, encoder, decoder, train):
        self.fold = fold
        self.router = Router(fold, base, source, encoder, decoder, train)
        self.roi = RoiV2(encoder, base, frozen)
        with (HOT / 'd16' / f'F{fold}' / 'roi_v2.pkl').open('rb') as stream:
            self.roi.models = pickle.load(stream)
        anchor = common.read(HOT / 'd16' / f'F{fold}' / 'inner_selection.json')['points']
        self.anchors = {name: anchor[reference] for name, reference in REF.items()}
        self.members = {}

    def load_frozen(self, source):
        for seed in (1, 2, 3):
            context = source['legacy']['contexts'][f'F{self.fold}_Y{seed}']['context']
            meta = context['model']
            parent = old_build(seed, 4, initial=False)
            parent.model[-1].end2end = False
            weights, adapter = cache.ROOT / meta['checkpoint'], cache.ROOT / context['adapters']
            assert common.sha(weights) == meta['checkpoint_sha256']
            assert common.sha(adapter) == context['adapters_sha256']
            parent.load_state_dict(torch.load(weights, map_location='cpu', weights_only=False)['state_dict'])
            member = RoutedModel(yolo, meta, parent)
            member.restore(torch.load(adapter, map_location='cpu', weights_only=False)['adapters'])
            member.shared.requires_grad_(False).eval()
            member.private.requires_grad_(False).eval()
            self.members[f'B0_Y{seed}'] = member


def mask_groups(predictions, heterogeneous, overlap):
    # A zero class vector contributes to localization but has no class votes.
    # Renormalizing by the class mass removes the L1 weight only from p_yolo.
    groups = fuse(predictions, [1.] * len(predictions), overlap)
    if heterogeneous:
        groups = [(score, pixels, probabilities / probabilities.sum() if probabilities.any() else probabilities, fallback, votes)
                  for score, pixels, probabilities, fallback, votes in groups]
    return groups


# 整理單張影像在各分支取得的候選，供融合與重複評估。
class ImageCandidates:
    def __init__(self, models, settings, rgb, features):
        self.models, self.settings, self.rgb = models, settings, rgb
        self.shape = rgb.shape[:2]
        self.product = models.router.route(features)
        heat = models.router.b_map(features, self.product)
        self.table = models.roi.tables[self.product]
        self.image = tensor_image(*letterbox(rgb, [heat]))[None].cuda()
        self.raw, self.proposals, self.grouped = {}, {}, {}

    def dense(self, member):
        if member not in self.raw:
            model = self.models.members[member]
            self.raw[member] = (routed_candidates(model, self.image, self.product) if member.startswith('B0_')
                                else candidate(model, self.image, self.product, self.models.roi.tables))
        return self.raw[member]

    def dense_masks(self, member):
        if member not in self.proposals:
            width = 1 if member == 'L1' else len(self.table)
            values = continuous_candidates(*self.dense(member), self.shape, width,
                                           self.settings['floor_member'], self.settings['long_side'])
            if member == 'L1':
                values['class_probs'] = [np.zeros(len(self.table), dtype=np.float32) for _ in values['scores']]
            self.proposals[member] = values
        return self.proposals[member]

    def groups(self, members, iou):
        identity = tuple(members), iou
        if identity not in self.grouped:
            self.grouped[identity] = mask_groups([self.dense_masks(name) for name in members], 'L1' in members, iou)
        return self.grouped[identity]

    def labels(self, predicted, betas):
        return classification(self.models.roi, self.product, self.rgb, predicted, betas)

    def predict(self, members, point):
        if len(members) == 1:
            prediction = single(self.dense(members[0]), self.shape, self.table, members[0], self.settings, point)
        else:
            groups = self.groups(members, point['cluster_iou'])
            prediction = fused_native(groups, self.shape, self.table, point['min_votes'], point['threshold'])
        rescued = False
        cutoff = point.get('fallback_threshold')
        if not len(prediction['scores']) and cutoff is not None:
            best = sorted(groups, key=lambda g: -g[0])[:1]
            prediction = fused_native(best, self.shape, self.table, 1, cutoff)
            rescued = bool(len(prediction['scores']))
        return prediction, self.labels(prediction, [point['beta']]), rescued


def single(dense, shape, table, member, settings, point):
    threshold = point.get('threshold', settings['floor_single'])
    if threshold > 1.:
        return empty(shape, len(table))
    prediction = decode(*dense, shape, [0] if member == 'L1' else table, point.get('mode', AGNOSTIC),
                        floor=threshold_floor(threshold, settings['floor_single']))
    if member == 'L1':
        prediction['class_probs'] = np.zeros((len(prediction['scores']), len(table)), dtype=np.float32)
    return subset(prediction, prediction['scores'].astype(np.float64) >= threshold)


def beta_grid(settings, members):
    return [1.] if members == ['L1'] else settings['betas']


def select_points(rows, options, betas, cap):
    choices = {}
    for name, option in options.items():
        thresholds, curve = sweep(rows, name, len(betas))
        for i, threshold in enumerate(thresholds):
            for j, beta in enumerate(betas):
                result = metrics(curve[i, j])
                rank = [*key(result), threshold]
                for policy in POLICIES:
                    if policy == 'd10_fp_cap' and result['fp'] > cap:
                        continue
                    if policy not in choices or rank > choices[policy]['rank']:
                        choices[policy] = dict(option, beta=beta, beta_index=j, threshold=threshold,
                                               inner=result, rank=rank, mode_key=name)
    assert set(choices) == set(POLICIES)
    return choices


# 依內折結果挑選救援條件，讓外折依固定設定執行。
def choose_fallback(rows, point, mode, limit=None):
    beta = point['beta_index']
    name, threshold = point['mode_key'], point['threshold']
    baseline = sum(count(row, name, beta, threshold) for row in rows)
    sample = []
    for row in rows:
        if row['gate_ng'] and not any(s >= threshold for s in row['modes'][name]['scores']):
            option = row['modes'][mode]
            sample.append(dict(row, modes={mode: dict(option, labels=[option['labels'][beta]])}))
    cutoff, result = choose_rescue(baseline, sample, mode, limit)
    return dict(point, fallback_threshold=cutoff, fallback_inner=metrics(result), fallback_eligible=len(sample))


def route_options(settings, tag, members):
    if len(members) == 1:
        return {tag: {}}
    return {f'{tag}/{iou}/{votes}': dict(cluster_iou=iou, min_votes=votes)
            for iou, votes in product(settings['cluster_iou'], settings['min_votes'])}


def fallback_mode(tag, iou):
    return f'{tag}/{iou}/R1'


@torch.inference_mode()
def epoch_row(model, models, views, settings, arm, row, index):
    rgb = cache.load_rgb(row)
    shape = rgb.shape[:2]
    betas = beta_grid(settings, [arm])
    if views.gate[index] >= models.router.threshold:
        product = views.product[index]
        image = tensor_image(*views.image(index, 4))[None].cuda()
        pred = single(candidate(model, image, product, models.roi.tables), shape,
                      models.roi.tables[product], arm, settings, {})
        labels = classification(models.roi, product, rgb, pred, betas)
    else:
        pred = empty(shape)
        labels = [pred['classes']] * len(betas)
    return image_record(row, truth(row, shape), {'single': (pred, labels)})


@torch.inference_mode()
def calibration_row(models, settings, row):
    rgb = cache.load_rgb(row)
    shape = rgb.shape[:2]
    score, features = models.router.gate(rgb)
    gate_ng = score >= models.router.threshold
    image = ImageCandidates(models, settings, rgb, features) if gate_ng else None
    output = {}
    for tag, members in settings['routes'].items():
        if tag in REF:
            continue
        betas = beta_grid(settings, members)
        if len(members) == 1:
            if image is None:
                pred = empty(shape)
                output[tag] = pred, [pred['classes']] * len(betas)
            else:
                pred = single(image.dense(members[0]), shape, image.table, members[0], settings, {})
                output[tag] = pred, image.labels(pred, betas)
            continue
        for iou in settings['cluster_iou']:
            if image is None:
                pred = best = empty(shape)
                pred = dict(pred, votes=np.empty(0))
                labels = first = [pred['classes']] * len(betas)
            else:
                groups = image.groups(members, iou)
                pred = fused_native(groups, shape, image.table, 1)
                labels = image.labels(pred, betas)
                best = fused_native(sorted(groups, key=lambda g: -g[0])[:1], shape, image.table, 1)
                first = image.labels(best, betas)
            output[fallback_mode(tag, iou)] = best, first
            for votes in settings['min_votes']:
                keep = pred['votes'] >= votes
                output[f'{tag}/{iou}/{votes}'] = subset(pred, keep), [values[keep] for values in labels]
    return dict(image_record(row, truth(row, shape), output), gate_ng=gate_ng)


def calibrate(models, settings, rows):
    cap = settings['fp_caps'][str(models.fold)]
    points = dict(models.anchors)
    for tag, members in settings['routes'].items():
        if tag in REF:
            continue
        choices = select_points(rows, route_options(settings, tag, members), beta_grid(settings, members), cap)
        if len(members) > 1:
            choices = {policy: choose_fallback(rows, point, fallback_mode(tag, point['cluster_iou']),
                                               cap if policy == 'd10_fp_cap' else None)
                       for policy, point in choices.items()}
        points[tag] = choices
    return points


@torch.inference_mode()
def outer_row(models, settings, points, row):
    rgb = cache.load_rgb(row)
    score, features = models.router.gate(rgb)
    gate_ng = score >= models.router.threshold
    image = ImageCandidates(models, settings, rgb, features) if gate_ng else None
    observed, traces = {}, {}
    for tag, members in settings['routes'].items():
        for policy, point in points[tag].items():
            if image is None:
                pred = empty(rgb.shape[:2])
                labels, rescued = [pred['classes']], False
            else:
                pred, labels, rescued = image.predict(members, point)
            name = f'{tag}/{policy}'
            observed[name] = pred, labels
            if len(members) > 1 and tag != R0:
                traces[name] = dict(rescued=rescued, triggered=gate_ng and point.get('fallback_threshold') is not None
                                    and (rescued or not len(pred['scores'])))
    result = image_record(row, truth(row, rgb.shape[:2]), observed)
    for name, (pred, _) in observed.items():
        result['modes'][name]['boxes'] = pred['boxes'].tolist()
        if name in traces:
            result['modes'][name]['r1'] = traces[name]
    return dict(result, gate_score=score, gate_ng=gate_ng, product=image.product if image else None, fold=models.fold)


@torch.inference_mode()
def benchmark(models, settings, rows, by_gate, members, point):
    def run(row):
        if common.STOP:
            raise InterruptedError('Stopped during latency measurement')
        torch.cuda.synchronize()
        start = time.perf_counter()
        rgb = cache.load_rgb(row)
        score, features = models.router.gate(rgb)
        torch.cuda.synchronize()
        stage1_ms = (time.perf_counter() - start) * 1000
        is_ng = score >= models.router.threshold
        if is_ng:
            ImageCandidates(models, settings, rgb, features).predict(members, point)
        torch.cuda.synchronize()
        return is_ng, stage1_ms, (time.perf_counter() - start) * 1000

    rng = np.random.default_rng(1)
    selected = {}
    for label in (False, True):
        pool = [row for row in rows if by_gate[row['image_id']] == label]
        selected[label] = [pool[i] for i in rng.choice(len(pool), settings['benchmark_images_per_label'], replace=False)]
    for row in selected[True][:settings['benchmark_warmup']]:
        run(row)
    torch.cuda.reset_peak_memory_stats()
    paths = {}
    for label, sample in selected.items():
        actual, stage1, total = zip(*(run(row) for row in sample))
        assert all(decision == label for decision in actual)
        paths['NG' if label else 'OK'] = dict(stage1=timings(stage1), pipeline=timings(total), image_ids=common.ids(sample))
    return dict(paths=paths, peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu=settings['gpu'],
                batch=1, warmup=settings['benchmark_warmup'], **META)
