# D19 的內折結果比較、外折回放與各路線延遲量測。
"""D19 inner selection, anchored outer replay and per-route live latency."""

from itertools import product
import pickle
import time

import numpy as np
from PIL import Image as Pillow
import torch
from torch import nn

import m2_d11_run as common
from m2_d12_run import digest
from m2_d15_eval import image_record
from m2_d15_model import decode, empty
from m2_d16_eval import POLICIES, subset, threshold_floor
from m2_d16_model import RoiV2, continuous_candidates, fused_native, routed_candidates
from m2_d17_eval import timings
from m2_d17_model import Router
from m2_d18_eval import choose_fallback, mask_groups, select_points
from m2_d18_model import classification
from m2_d19_data import source_image, tensor_sample
from m2_d19_model import build, decode_raw
from m2_d19_stage import DATA, WEIGHTS
from m2_d8_model import RoutedModel
from m2_d19_train import status
import m2_d5_yolo as yolo


R0 = 'R0_D16_E1_ROIv2'
B1 = 'B1_E1_ROIv2_R1'
B2 = 'B2_B0_s1_ROIv2'
RAW = 'B2_Raw_B0_s1_ROIv2'
L1 = 'S_D19_L1_ROIv2'
ENSEMBLE = 'E_B0_plus_D19L1_R1'


def blocks(output, folder, rows, identity, observe, size, progress, stopped):
    complete = []
    for start in range(0, len(rows), size):
        if stopped():
            raise InterruptedError('D19 stopped between evaluation blocks')
        part = rows[start:start + size]
        end = start + len(part)
        path = folder / f'{start:05}.json'
        if path.is_file():
            saved = common.read(path)
            values = saved['rows']
            assert saved['identity'] == identity and saved['next_index'] == end
            assert saved['rows_sha256'] == digest(values) and saved['independent_test_read'] is False
        else:
            values = [observe(row) for row in part]
            common.save(path, dict(identity=identity, rows=values, rows_sha256=digest(values), next_index=end,
                                   independent_test_read=False))
        assert common.ids(values) == common.ids(part)
        complete.extend(values)
        status(output, 'evaluation_checkpoint', dict(progress, saved=end, total=len(rows)))
    return complete


# 將單類別模型、對照分支及路由資訊集中建立。
class Models:
    def __init__(self, root, hot, settings, base, source, encoder, decoder, rows, d5_points, device, *, fold=2, rgb_hot=None):
        self.root, self.hot, self.settings, self.device = root, hot, settings, device
        self.data = root / DATA
        self.images = (hot if rgb_hot is None else rgb_hot) / 'rgb' / DATA
        self.source = source
        self.fold = fold
        self.router = Router(fold, base, source, encoder, decoder, rows, work_dir=hot, data_dir=self.data)
        classes = common.read(self.data / 'classes.json')
        products = classes['products']
        assert products == [self.router.names[i] for i in range(len(products))]
        table = [[c['class_id'] for c in classes['classes'] if c['category'] == name] for name in products]
        frozen = common.read(root / 'configs/m2_d16.json')
        self.roi = RoiV2(encoder, base, frozen, tables=table)
        with (hot / 'd16/roi_v2.pkl').open('rb') as stream:
            self.roi.models = pickle.load(stream)
        head = torch.load(hot / 'd5/product_head.pt', map_location='cpu', weights_only=False)
        assert list(head['products']) == products
        assert head['train_ids_hash'] == d5_points['proof']['inner_train']['ids_hash']
        assert head['feature_context']['weight_sha256'] == base['weight_sha256']
        assert (head['feature_context']['layer'], head['feature_context']['input_size']) == (base['target_layers'][-1], 448)
        self.d5_head = nn.Linear(768, len(products)).to(device).eval().requires_grad_(False)
        self.d5_head.load_state_dict(head['state_dict'])
        self.members = {}

    def load_anchors(self):
        width = common.read(self.root / 'configs/m2_d8.json')['width']
        for seed in (1, 2, 3):
            locked = self.source['legacy']['contexts'][f'F{self.fold}_Y{seed}']['context']
            parent = build(self.settings, self.device, self.root / WEIGHTS, classes=69, initial=False)
            weights = torch.load(self.hot / f'd5/b0-{seed}.pt', map_location='cpu', weights_only=False)
            parent.load_state_dict(weights['state_dict'])
            if seed == 1:
                self.members['Raw'] = parent
            adapted = RoutedModel(yolo, locked['model'], parent, tables=self.roi.tables, adapter_width=width)
            source_adapter = torch.load(self.hot / f'd5/s-{seed}.pt', map_location='cpu', weights_only=False)
            adapted.restore(source_adapter['adapters'])
            adapted.shared.requires_grad_(False).eval()
            adapted.private.requires_grad_(False).eval()
            self.members[f'B0_Y{seed}'] = adapted

    def route(self, features, flavour):
        if flavour == 'd5':
            return int(self.d5_head(features[:, -1, 0].float()).argmax(1).item())
        return self.router.route(features)

    def raw_heat(self, features):
        return np.maximum(self.router.decoder_heat(self.router.B, features), np.float32(0))

    def normalize_heat(self, heat, product_id):
        return heat / (heat + np.float32(self.router.B_scale[self.router.names[product_id]]))

    def dense(self, name, value, product_id):
        model = self.members[name]
        if name.startswith('B0_'):
            return routed_candidates(model, value, product_id)
        if name == 'L1S':
            return model.decode(value)
        return decode_raw(model, value, self.roi.tables[product_id], self.device)

    def load(self, row):
        return source_image(self.images, self.data, row, image_reader=self.read_image)

    def read_image(self, row):
        with Pillow.open(self.images / row['image_path']) as image:
            return np.ascontiguousarray(np.asarray(image.convert('RGB'))[..., ::-1])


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

    def solo(self, member, point):
        raw, product_id = self.dense(member)
        table = self.models.roi.tables[product_id]
        floor = self.settings['floor_single']
        cutoff = point.get('threshold', floor)
        if cutoff > 1.:
            return empty(self.shape, len(table), device=self.device), product_id
        foreground = member in ('L1', 'L1S')
        pred = decode(*raw, self.shape, [0] if foreground else table, point.get('mode', 'class_agnostic'),
                      floor=threshold_floor(cutoff, floor), size=self.settings['size'])
        if foreground:
            pred['class_probs'] = np.zeros((len(pred['scores']), len(table)), dtype=np.float32)
        return subset(pred, pred['scores'].astype(np.float64) >= cutoff), product_id

    def groups(self, members, overlap):
        identity = tuple(members), overlap
        _, product_id = self.route('anchor')
        if identity not in self.fused:
            table = self.models.roi.tables[product_id]
            for name in members:
                if name in self.proposals:
                    continue
                raw, _ = self.dense(name)
                foreground = name in ('L1', 'L1S')
                width = 1 if foreground else len(table)
                proposals = continuous_candidates(*raw, self.shape, width, self.settings['floor_member'],
                                                  self.settings['long_side'], size=self.settings['size'])
                if foreground:
                    proposals['class_probs'] = [np.zeros(len(table), dtype=np.float32) for _ in proposals['scores']]
                self.proposals[name] = proposals
            self.fused[identity] = mask_groups([self.proposals[name] for name in members],
                                             members[-1] in ('L1', 'L1S'), overlap)
        return self.fused[identity], product_id

    def classify(self, pred, product_id, betas):
        return classification(self.models.roi, product_id, self.rgb, pred, betas)

    def predict(self, members, point):
        trigger = rescued = False
        if len(members) == 1:
            pred, product_id = self.solo(members[0], point)
        else:
            groups, product_id = self.groups(members, point['cluster_iou'])
            table = self.models.roi.tables[product_id]
            pred = fused_native(groups, self.shape, table, point['min_votes'], point['threshold'], device=self.device)
            cutoff = point.get('fallback_threshold')
            trigger = not len(pred['scores']) and cutoff is not None
            if trigger:
                best = sorted(groups, key=lambda row: -row[0])[:1]
                pred = fused_native(best, self.shape, table, 1, cutoff, device=self.device)
                rescued = bool(len(pred['scores']))
        return pred, self.classify(pred, product_id, [point['beta']]), dict(triggered=trigger, rescued=rescued)


def ground_truth(samples, shape):
    return [item for item, _ in samples], np.asarray([mask for _, mask in samples], dtype=bool).reshape(-1, *shape)


def payload(models, row):
    bgr, samples = models.load(row)
    score, features = models.router.gate(np.ascontiguousarray(bgr[..., ::-1]))
    passed = score >= models.router.threshold
    return bgr.shape[:2], ground_truth(samples, bgr.shape[:2]), score, Image(models, bgr, features) if passed else None


# 產生內折操作點用的單張評估列。
@torch.inference_mode()
def inner_row(models, row, routes):
    settings = models.settings
    shape, truth, score, image = payload(models, row)
    observed = {}
    for tag, members in routes.items():
        betas = [1.] if members in (['L1'], ['L1S']) else settings['roi_beta']
        if len(members) == 1:
            if image is None:
                pred = empty(shape, device=models.device)
                observed[tag] = pred, [pred['classes']] * len(betas)
            else:
                pred, pid = image.solo(members[0], {})
                observed[tag] = pred, image.classify(pred, pid, betas)
            continue
        for iou in settings['cluster_iou']:
            if image is None:
                pred = best = empty(shape, device=models.device)
                pred = dict(pred, votes=np.empty(0))
                labels = first = [pred['classes']] * len(betas)
            else:
                groups, pid = image.groups(members, iou)
                table = models.roi.tables[pid]
                pred = fused_native(groups, shape, table, 1, device=models.device)
                labels = image.classify(pred, pid, betas)
                best = fused_native(sorted(groups, key=lambda g: -g[0])[:1], shape, table, 1, device=models.device)
                first = image.classify(best, pid, betas)
            observed[f'{tag}/{iou}/R1'] = best, first
            for votes in settings['min_votes']:
                keep = pred['votes'] >= votes
                observed[f'{tag}/{iou}/{votes}'] = subset(pred, keep), [item[keep] for item in labels]
    return dict(image_record(row, truth, observed), gate_ng=image is not None, gate_score=score)


def select(settings, rows, tag):
    members = settings['routes'][tag]
    betas = [1.] if members in (['L1'], ['L1S']) else settings['roi_beta']
    cap = settings['fp_cap']
    if len(members) == 1:
        return select_points(rows, {tag: {}}, betas, cap)
    options = {f'{tag}/{iou}/{votes}': dict(cluster_iou=iou, min_votes=votes)
               for iou, votes in product(settings['cluster_iou'], settings['min_votes'])}
    points = select_points(rows, options, betas, cap)
    return {policy: choose_fallback(rows, value, f'{tag}/{value["cluster_iou"]}/R1',
                                    cap if policy == 'd10_fp_cap' else None)
            for policy, value in points.items()}


# 回放已固定的外折路線，記錄最終判決和瑕疵。
@torch.inference_mode()
def outer_row(models, points, row):
    shape, truth, score, image = payload(models, row)
    observed, traces = {}, {}
    for tag, members in models.settings['routes'].items():
        for policy in POLICIES:
            name = f'{tag}/{policy}'
            if image is None:
                pred = empty(shape, device=models.device)
                labels, trace = [pred['classes']], dict(triggered=False, rescued=False)
            else:
                pred, labels, trace = image.predict(members, points[tag][policy])
            observed[name] = pred, labels
            traces[name] = trace
    result = image_record(row, truth, observed)
    for name, (pred, _) in observed.items():
        result['modes'][name]['boxes'] = pred['boxes'].tolist()
        if name.split('/')[0] in models.settings.get('rescue_routes', (B1, ENSEMBLE)):
            result['modes'][name]['r1'] = traces[name]
    return dict(result, gate_score=score, gate_ng=image is not None, product=image.route('anchor')[1] if image else None,
                fold=models.settings['fold'])


@torch.inference_mode()
def benchmark(models, rows, by_gate, members, point, stopped):
    settings, device = models.settings, models.device

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def run(row):
        if stopped():
            raise InterruptedError('D19 stopped during latency measurement')
        synchronize()
        start = time.perf_counter()
        bgr = models.read_image(row)
        score, features = models.router.gate(np.ascontiguousarray(bgr[..., ::-1]))
        synchronize()
        stage1 = (time.perf_counter() - start) * 1000
        gate_ng = score >= models.router.threshold
        if gate_ng:
            Image(models, bgr, features).predict(members, point)
        synchronize()
        return gate_ng, stage1, (time.perf_counter() - start) * 1000

    rng = np.random.default_rng(1)
    selected = {}
    for label in (False, True):
        pool = [row for row in rows if by_gate[row['image_id']] == label]
        selected[label] = [pool[i] for i in rng.choice(len(pool), settings['benchmark_images_per_label'], replace=False)]
    for row in selected[True][:settings['benchmark_warmup']]:
        run(row)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    paths = {}
    for label, sample in selected.items():
        choices, gate, total = zip(*(run(row) for row in sample))
        assert all(choice == label for choice in choices)
        paths['NG' if label else 'OK'] = dict(stage1=timings(gate), pipeline=timings(total), image_ids=common.ids(sample))
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
    return dict(paths=paths, peak_allocated_bytes=peak, batch=1, warmup=settings['benchmark_warmup'],
                independent_test_read=False)
