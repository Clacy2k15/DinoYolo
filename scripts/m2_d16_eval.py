# D16 的多模型路由、內折校準與凍結路線評估。
"""D16 model routing, inner-only calibration, and frozen batch-one inference."""

from itertools import product as combinations
import math
import pickle
import time

import numpy as np
import torch

import m2_d11_run as common
from m2_d12_run import digest
import m2_d5_yolo as yolo
from m2_d8_model import RoutedModel
from m2_d15_eval import count, image_record, key, metrics
from m2_d15_model import Roi, build, decode, empty, raw_candidates
from m2_d15_signals import Routing, cache, letterbox, tensor_image, truth
from m2_d16_fusion import fuse
from m2_d16_model import RoiV2, continuous_candidates, fused_native, routed_candidates
from m2_d16_stage import CACHE, META, OUT, verified, D15


POLICIES = ('max_class_f1','d10_fp_cap')
MODES = ('class_aware','class_agnostic')
R0 = 'R0_D15_Y4_ROIv1'
A1 = 'A1_D15_Y4_ROIv2'
BASE = 'B0_D10_S_G1_Y1'


def checkpoints(folder, rows, identity, observe, block, **state):
    observed = []
    for start in range(0,len(rows),block):
        if common.STOP:
            raise InterruptedError('D16 received a stop signal')
        subset = rows[start:start+block]
        path = folder / f'{start:05}.json'
        end = start + len(subset)
        if path.exists():
            checkpoint = common.read(path)
            values = checkpoint['rows']
            assert checkpoint['identity'] == identity and checkpoint['next_index'] == end
            assert checkpoint['rows_sha256'] == digest(values) and checkpoint['independent_test_read'] is False
        else:
            values = [observe(row) for row in subset]
            common.save(path,dict(identity=identity,next_index=end,rows=values,rows_sha256=digest(values),**META))
        assert common.ids(values) == common.ids(subset)
        observed.extend(values)
        common.status(OUT,'evaluation_checkpoint',saved=end,total=len(rows),**state,**META)
    return observed


def threshold_floor(threshold, floor):
    return max(floor, float(np.nextafter(np.float32(threshold),np.float32(-np.inf))))


def subset(pred, keep):
    picks = np.flatnonzero(keep)
    return {name: values[torch.as_tensor(picks,device=values.device)] if torch.is_tensor(values) else values[picks]
            for name, values in pred.items()}


def layout(settings):
    configs = {}
    for route, members in settings['routes'].items():
        if route in (R0,A1):
            continue
        if len(members) == 1:
            configs[route] = {mode:dict(mode=mode) for mode in MODES}
        else:
            schemes = ('equal','b0_heavy') if any(m.startswith('D15') for m in members) else ('equal',)
            combos = combinations(settings['cluster_iou'],settings['min_votes'],schemes)
            configs[route] = {f'{iou:.2f}-{votes}-{scheme}':dict(cluster_iou=iou,min_votes=votes,weight_scheme=scheme)
                              for iou,votes,scheme in combos}
    return configs


def ensemble_weights(members, scheme):
    return [.6 if scheme == 'b0_heavy' and m.startswith('D15') else 1. for m in members]


# 載入各凍結分支、分類頭及融合設定，提供單張候選推論。
class Models:
    def __init__(self, fold, settings, source, base, encoder, decoder, development, tables, source_id):
        self.settings = settings
        self.members = settings['routes']
        self.configs = layout(settings)
        self.router = Routing(fold,base,source,encoder,decoder,development,tables)
        self.fold = fold
        self.models = {}
        self.anchor = {}
        cached = CACHE/'d15'/f'F{fold}'
        self.router.pc_scales = common.read(cached/'pc672_scales.json')['scales']
        self.v1 = Roi(encoder,base)
        with (cached/'roi.pkl').open('rb') as stream:
            self.v1.models = pickle.load(stream)
        self.v2 = RoiV2(encoder,base,settings)
        self.fit_roi(tables['inner_train'],source_id)
        for seed in (1,2,3):
            data = source['legacy']['contexts'][f'F{fold}_Y{seed}']['context']
            meta = data['model']
            parent = build(seed,4,initial=False)
            parent.model[-1].end2end = False
            checkpoint = cache.ROOT/meta['checkpoint']
            assert common.sha(checkpoint) == meta['checkpoint_sha256']
            parent.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'])
            model = RoutedModel(yolo,meta,parent)
            adapter = cache.ROOT/data['adapters']
            assert common.sha(adapter) == data['adapters_sha256']
            model.restore(torch.load(adapter,map_location='cpu',weights_only=False)['adapters'])
            model.shared.requires_grad_(False).eval()
            model.private.requires_grad_(False).eval()
            self.models[f'B0_Y{seed}'] = model
        for channels in (4,5):
            location = cached/f'Y{channels}'
            selection = common.read(location/'complete.json')
            assert selection['checkpoint'] == settings['checkpoint_names'][str(fold)][str(channels)]
            checkpoint = location/selection['checkpoint']
            assert common.sha(checkpoint) == selection['checkpoint_sha256']
            model = build(1,channels,initial=False)
            state = torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert state['context'] == selection['context'] and state['epoch'] == selection['selected_epoch']
            model.load_state_dict(state['state_dict'])
            self.models[f'D15_Y{channels}'] = model.requires_grad_(False).eval()
            if channels == 4:
                self.anchor = selection['points']['ROI']

    def fit_roi(self, rows, source_id):
        folder = OUT/f'F{self.fold}'
        path, metadata = folder/'roi_v2.pkl', folder/'roi_v2.json'
        identity = dict(source_sha256=source_id,inner_train_ids=digest(common.ids(rows)),fold=self.fold,**META)
        if metadata.exists():
            record = common.read(metadata)
            assert record['identity'] == identity and common.sha(path) == record['sha256']
            with path.open('rb') as stream:
                self.v2.models = pickle.load(stream)
        else:
            common.status(OUT,'roi_v2_fitting',fold=self.fold,**META)
            result = self.v2.fit(rows,self.router.products)
            assert result['samples'] == {2:533,3:520}[self.fold]
            common.atomic(path,lambda stream:pickle.dump(self.v2.models,stream))
            common.save(metadata,dict(identity=identity,sha256=common.sha(path),**result))

    def raw(self, rgb, features, members):
        product = self.router.route(features)
        b = self.router.b_map(features,product)
        need_pc = 'D15_Y5' in members
        if need_pc:
            heat = [b,self.router.pc_map(self.router.pc_raw(rgb,product),product)]
        else:
            heat = [b]
        color, maps = letterbox(rgb,heat)
        image = tensor_image(color,maps)[None].cuda()
        results = {}
        for name in members:
            model = self.models[name]
            if name.startswith('B0'):
                results[name] = routed_candidates(model,image[:,:4],product)
            else:
                own = image if name == 'D15_Y5' else image[:,:4]
                results[name] = raw_candidates(model,own,product,self.v2.tables)
        return product, results

    def solo(self, raw, shape, table, point, anchor=False):
        floor = self.settings['floor_single']
        threshold = point.get('threshold',floor)
        if threshold > 1.:
            return empty(shape,len(table))
        pred = decode(*raw,shape,table,point['mode'],floor=threshold_floor(threshold,floor))
        return pred if anchor or 'threshold' not in point else subset(pred,pred['scores'].astype(np.float64)>=threshold)

    def segments(self, raw, shape, table):
        return {name:continuous_candidates(*item,shape,len(table),self.settings['floor_member'],
                                          self.settings['fusion_long_side']) for name,item in raw.items()}

    def classes(self, roi, product, rgb, pred, betas):
        probs = roi.probabilities(product,rgb,pred) if any(betas) else None
        return [roi.blend(product,pred,probs,beta) for beta in betas]

    @torch.inference_mode()
    def inner(self, row):
        rgb = cache.load_rgb(row)
        shape = rgb.shape[:2]
        gate, features = self.router.gate(rgb)
        gt = truth(row,shape)
        record = image_record(row,gt,{})
        beta = self.settings['beta']

        def capture(name, pred, labels):
            record['modes'].update(image_record(row,gt,{name:(pred,labels)})['modes'])

        if gate >= self.router.threshold:
            prod, raw = self.raw(rgb,features,self.members['E3_All5_ROIv2'])
            table = self.v2.tables[prod]
            for policy, point in self.anchor.items():
                pred = self.solo(raw['D15_Y4'],shape,table,point,anchor=True)
                capture(f'{A1}/{policy}',pred,self.classes(self.v2,prod,rgb,pred,beta))
            segments = self.segments(raw,shape,table)
            for route, options in self.configs.items():
                members = self.members[route]
                computed = {}
                for name, option in options.items():
                    if 'mode' in option:
                        pred = self.solo(raw[members[0]],shape,table,option)
                        labels = self.classes(self.v2,prod,rgb,pred,beta)
                    else:
                        identity = (option['cluster_iou'],option['weight_scheme'])
                        if identity not in computed:
                            weights = ensemble_weights(members,option['weight_scheme'])
                            groups = fuse([segments[m] for m in members],weights,option['cluster_iou'])
                            pred = fused_native(groups,shape,table,1)
                            labels = self.classes(self.v2,prod,rgb,pred,beta)
                            computed[identity] = pred,labels
                        pred, labels = computed[identity]
                        keep = pred['votes'] >= option['min_votes']
                        if option['min_votes'] > 1:
                            pred = subset(pred,keep)
                            labels = [values[keep] for values in labels]
                    capture(f'{route}/{name}',pred,labels)
        else:
            pred = empty(shape)
            item = pred,[pred['classes']]*len(beta)
            observed = {f'{route}/{name}':item for route, options in self.configs.items() for name in options}
            observed.update({f'{A1}/{policy}':item for policy in POLICIES})
            record['modes'] = image_record(row,gt,observed)['modes']
        return record

    def predict(self, rgb, route, point, prod, raw, candidates):
        shape, table = rgb.shape[:2], self.v2.tables[prod]
        members = self.members[route]
        if len(members) == 1:
            pred = self.solo(raw[members[0]],shape,table,point,anchor=route in (R0,A1))
        else:
            weights = ensemble_weights(members,point['weight_scheme'])
            groups = fuse([candidates[m] for m in members],weights,point['cluster_iou'])
            pred = fused_native(groups,shape,table,point['min_votes'],point['threshold'])
        roi = self.v1 if route == R0 else self.v2
        labels = self.classes(roi,prod,rgb,pred,[point['beta']])[0]
        return pred,[labels]

    @torch.inference_mode()
    def outer(self, row, points, gate_anchor):
        rgb = cache.load_rgb(row)
        shape = rgb.shape[:2]
        score, features = self.router.gate(rgb)
        is_ng = score >= self.router.threshold
        prod = None
        expected = gate_anchor[row['image_id']]
        assert score == float(expected['C0_G1_ref_score']) and is_ng == (expected['C0_G1_ref_ng']=='True')
        observed = {}
        if is_ng:
            prod, raw = self.raw(rgb,features,self.members['E3_All5_ROIv2'])
            candidates = self.segments(raw,shape,self.v2.tables[prod])
        for route, values in points.items():
            for policy, point in values.items():
                item = self.predict(rgb,route,point,prod,raw,candidates) if is_ng else (empty(shape),[np.empty(0,dtype=int)])
                observed[f'{route}/{policy}'] = item
        record = image_record(row,truth(row,shape),observed)
        record.update(fold=self.fold,gate_score=score,gate_ng=is_ng,product=prod)
        for name, (pred,_) in observed.items():
            record['modes'][name]['boxes'] = pred['boxes'].tolist()
        return record

    @torch.inference_mode()
    def benchmark(self, rows, by_gate, route, point):
        def run(row):
            torch.cuda.synchronize()
            start = time.perf_counter()
            rgb = cache.load_rgb(row)
            score, features = self.router.gate(rgb)
            torch.cuda.synchronize()
            gate_ms = (time.perf_counter()-start)*1000
            is_ng = score >= self.router.threshold
            if is_ng:
                members = self.members[route]
                prod, raw = self.raw(rgb,features,members)
                candidates = self.segments(raw,rgb.shape[:2],self.v2.tables[prod]) if len(members)>1 else None
                self.predict(rgb,route,point,prod,raw,candidates)
            torch.cuda.synchronize()
            return is_ng,gate_ms,(time.perf_counter()-start)*1000

        def timings(values):
            return dict(p50=float(np.median(values)),p95=float(np.quantile(values,.95)),raw_ms=list(values))

        rng = np.random.default_rng(1)
        count_ = self.settings['benchmark_images_per_label']
        selected = {}
        for label in (False,True):
            pool = [r for r in rows if by_gate[r['image_id']]==label]
            selected[label] = [pool[i] for i in rng.choice(len(pool),count_,replace=False)]
        for row in selected[True][:self.settings['benchmark_warmup']]:
            run(row)
        torch.cuda.reset_peak_memory_stats()
        output = {}
        for label, sample in selected.items():
            gates, stage1, total = zip(*(run(row) for row in sample))
            assert all(g==label for g in gates)
            output['NG' if label else 'OK'] = dict(stage1=timings(stage1),pipeline=timings(total),image_ids=common.ids(sample))
        return dict(paths=output,peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu='NVIDIA L4',
                    batch=1,warmup=self.settings['benchmark_warmup'],**META)


# 枚舉門檻組合，量化各操作點的偵測與分類結果。
def sweep(rows, mode, num_beta):
    scores = sorted({s for row in rows for s in row['modes'][mode]['scores']},reverse=True)
    first = math.nextafter(scores[0],math.inf) if scores else 1.
    thresholds = [first,*scores]
    index = {s:i for i,s in enumerate(thresholds)}
    events = np.zeros((len(thresholds),num_beta,10),dtype=np.int32)
    for row in rows:
        last = np.stack([count(row,mode,b,first) for b in range(num_beta)])
        events[0] += last
        for value in sorted(set(row['modes'][mode]['scores']),reverse=True):
            current = np.stack([count(row,mode,b,value) for b in range(num_beta)])
            events[index[value]] += current-last
            last = current
    return thresholds,events.cumsum(axis=0)


# 依內折候選選出設定，供外折回放直接使用。
def calibrated(model, rows):
    cap, betas = model.settings['fp_caps'][str(model.fold)],model.settings['beta']
    results = {R0:model.anchor,A1:{}}
    for policy, point in model.anchor.items():
        if policy == 'd10_fp_cap':
            assert point['inner']['fp'] <= cap, f'F{model.fold} D15 anchor exceeds FP cap {cap}'
        name = f'{A1}/{policy}'
        threshold = model.settings['floor_single']
        ranked = []
        for index, beta in enumerate(betas):
            result = metrics(sum(count(row,name,index,threshold) for row in rows))
            ranked.append(((*key(result),-index),point | dict(beta=beta,beta_index=index,inner=result)))
        selected = max(ranked,key=lambda v:v[0])[1]
        if policy == 'd10_fp_cap':
            # Preserve the D15 detection operating point for the ROI ablation.
            live_fp = selected['inner']['fp']
            selected['fp_cap_audit'] = dict(limit=cap,d15_anchor_fp=point['inner']['fp'],
                                            d16_live_fp=live_fp,d16_live_within_cap=live_fp <= cap)
        results[A1][policy] = selected
    for route, options in model.configs.items():
        choices = {}
        for name, option in options.items():
            thresholds, totals = sweep(rows,f'{route}/{name}',len(betas))
            for i, t in enumerate(thresholds):
                for j, beta in enumerate(betas):
                    result = metrics(totals[i,j])
                    rank = (*key(result), t, -j)
                    for policy in POLICIES:
                        if policy == 'd10_fp_cap' and result['fp'] > cap:
                            continue
                        if policy not in choices or rank > choices[policy][0]:
                            choices[policy] = rank,dict(**option,beta=beta,beta_index=j,threshold=t,inner=result)
        assert choices.keys() == set(POLICIES)
        results[route] = {policy:value for policy,(_,value) in choices.items()}
    return results


def anchor_rows(receipt, fold, route, rows, block):
    prior = []
    for i in range(0,len(rows),block):
        name = f'F{fold}/outer/{route}/{i:05}.json'
        path = verified(D15,receipt,name,CACHE/'d15'/name)
        pack = common.read(path)
        assert pack['independent_test_read'] is False and pack['rows_sha256'] == digest(pack['rows'])
        prior.extend(pack['rows'])
    assert common.ids(prior) == common.ids(rows)
    return prior


def check_replay(current, expected):
    for new, old in zip(current,expected,strict=True):
        for name in ('image_id','gt_classes','tiny','gate_score','gate_ng','product'):
            assert new[name] == old[name], (new['image_id'],name)
        for policy in POLICIES:
            actual = new['modes'][f'{R0}/{policy}']
            assert {k:actual[k] for k in ('iou','labels','scores')} == old['modes'][policy], (new['image_id'],policy)
