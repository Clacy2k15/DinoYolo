# D17 的基本路線與救援分支評估，以內折決定操作點。
"""Inner-only operating points and gate-conditional D17 inference."""

from itertools import product
import time

import numpy as np
import torch

from m2_d15_eval import count, image_record, key, metrics
from m2_d15_model import empty
from m2_d15_signals import cache, truth
from m2_d16_eval import POLICIES, sweep
from m2_d16_model import fused_native
from m2_d17_geometry import votes


R0 = 'R0_D16_E1_ROIv2'
FALLBACK = 'T6_BestBase_Fallback'
ZOOM = 'T7_BestBase_Fallback_Zoom'


def conditions(settings):
    output = {}
    for route, recipe in settings['routes'].items():
        if route.startswith(('R0_', 'T1_', 'T2_')):
            continue
        field = 'vote_rule' if recipe['tta'] else 'min_votes'
        for iou, rule in product(settings['cluster_iou'],settings['vote_rules'] if recipe['tta'] else settings['min_votes']):
            output[f'{route}/{iou:.2f}-{rule}'] = (route,{'cluster_iou':iou,field:rule})
    return output


def total(rows, name, beta=0, threshold=0.):
    return sum((count(row,name,beta,threshold) for row in rows),start=np.zeros(10,dtype=np.int64))


# 先在內折比較基本路線，固定外折要回放的操作設定。
def select_base(rows, settings, anchor, fold):
    limit = settings['fp_caps'][str(fold)]
    beta = settings['betas']
    selected = {R0:anchor}
    for tag in (r for r in settings['routes'] if r.startswith(('T1_','T2_'))):
        selected[tag] = {}
        for policy, fixed in anchor.items():
            options = [metrics(total(rows,f'{tag}/{policy}',idx)) for idx in range(len(beta))]
            i = max(range(len(beta)),key=lambda idx:(*key(options[idx]),-idx))
            assert policy != 'd10_fp_cap' or options[i]['fp'] <= limit
            selected[tag][policy] = dict(cluster_iou=fixed['cluster_iou'],min_votes=fixed['min_votes'],
                                         threshold=fixed['threshold'],beta=beta[i],beta_index=i,inner=options[i])
    ranks = {}
    for name,(tag,point) in conditions(settings).items():
        choices = selected.setdefault(tag,{})
        thresholds, grid = sweep(rows,name,len(beta))
        for i,cutoff in enumerate(thresholds):
            for j,b in enumerate(beta):
                result = metrics(grid[i,j])
                rank = (*key(result),cutoff,-j)
                for policy in POLICIES:
                    if policy == 'd10_fp_cap' and result['fp'] > limit:
                        continue
                    slot = tag,policy
                    if slot not in ranks or rank > ranks[slot]:
                        choices[policy] = dict(**point,threshold=cutoff,beta=b,beta_index=j,inner=result,mode_key=name)
                        ranks[slot] = rank
    assert all(set(choices)==set(POLICIES) for choices in selected.values())
    return selected


def best_base(folds, recipes):
    scored = {}
    for name,recipe in recipes.items():
        if name == R0:
            continue
        points = [routes[name]['max_class_f1']['inner'] for routes in folds.values()]
        ctp, tp, fp, gt = (sum(m[k] for m in points) for k in ('class_tp','tp','fp','gt'))
        denominator = gt+tp+fp
        scored[name] = (2*ctp/denominator,2*tp/denominator,-fp,-int(recipe['tta']),-int(recipe['sp']),-int(recipe['roi']=='v1g'))
    return max(scored,key=scored.get),scored


def detection_key(tag, policy, point):
    return point.get('mode_key',f'{tag}/{policy}')


def base_is_empty(row, name, point):
    return not any(s>=point['threshold'] for s in row['modes'][name]['scores'])


# 依既定限制評估救援候選與操作門檻。
def choose_rescue(baseline, candidates, name, limit=None):
    """Every candidate replaces exactly one baseline zero, so counts are additive."""
    totals = np.asarray(baseline,dtype=np.int64).copy()
    best = (key(metrics(totals)),None,totals.copy())
    if limit is not None:
        assert metrics(totals)['fp'] <= limit
    events = {}
    for row in candidates:
        mode = row['modes'][name]
        if not mode['scores']:
            continue
        score, = mode['scores']
        delta = count(row,name,0,score)-count(row,name,0,float('inf'))
        events[score] = events.get(score,0)+delta
    for score,delta in sorted(events.items(),reverse=True):
        totals += delta
        current = metrics(totals)
        if (limit is None or current['fp'] <= limit) and key(current)>best[0]:
            best = key(current),score,totals.copy()
    return best[1],best[2]


def proposal_passes(pred, threshold):
    return threshold is not None and len(pred['scores']) > 0 and pred['scores'][0] >= threshold


# 保存單張影像可重用的推論資訊與候選結果。
class ImageInference:
    """Keep one image's candidate groups in RAM and reuse them for fallback."""

    def __init__(self, models, rgb, features):
        self.models, self.rgb = models,rgb
        self.settings = models.settings
        self.product = models.router.route(features)
        self.heat = models.router.b_map(features,self.product)
        self.table = models.roi['v1'].tables[self.product]
        self.candidates, self.groups, self.zooms = {},{},{}

    def flip(self, recipe):
        return recipe['tta'] and self.models.router.names[self.product] in self.settings['tta_products']

    def prepare_both_arms(self):
        recipes = self.settings['routes']
        flips = {self.flip(recipe) for recipe in recipes.values()}
        for flip in sorted(flips):
            self.candidates[flip] = self.models.views(self.rgb,self.heat,self.product,flip,(False,True))

    def groups_for(self, recipe, point):
        sp, flip = recipe['sp'],self.flip(recipe)
        if flip not in self.candidates:
            self.candidates[flip] = self.models.views(self.rgb,self.heat,self.product,flip,(sp,))
        members = self.candidates[flip][sp]
        k = sp,flip,point['cluster_iou']
        if k not in self.groups:
            self.groups[k] = self.models.group(members,point)
        return self.groups[k],len(members)

    def main(self, recipe, point):
        groups, views = self.groups_for(recipe,point)
        return fused_native(groups,self.rgb.shape[:2],self.table,votes(point,views,self.settings),point.get('threshold',0.))

    def fallback(self, recipe, point):
        groups,_ = self.groups_for(recipe,point)
        best = sorted(groups,key=lambda g:-g[0])[:1]
        return fused_native(best,self.rgb.shape[:2],self.table,1)

    def zoom(self, recipe, point):
        k = recipe['sp'],self.flip(recipe),point['cluster_iou']
        if k not in self.zooms:
            self.zooms[k] = self.models.zoom(self.rgb,self.heat,self.product,recipe,point)
        return self.zooms[k]

    def classify(self, pred, recipe, betas):
        return self.models.labels(self.rgb,self.product,pred,recipe['roi'],betas)

    def predict(self, recipe, point, t_fallback, t_zoom):
        pred = self.main(recipe,point)
        source = 'base' if len(pred['scores']) else 'none'
        triggers = []
        if source == 'none' and t_fallback is not None:
            triggers.append('R1')
            fallback = self.fallback(recipe,point)
            if proposal_passes(fallback,t_fallback):
                pred,source = fallback,'R1'
        if source == 'none' and t_zoom is not None:
            triggers.append('R2')
            zoom = self.zoom(recipe,point)
            if proposal_passes(zoom,t_zoom):
                pred,source = zoom,'R2'
        return pred,self.classify(pred,recipe,[point['beta']]),dict(source=source,triggers=triggers)


def capture(row, gt, record, name, pred, labels):
    mode = image_record(row,gt,{name:(pred,labels)})['modes'][name]
    mode['boxes'] = pred['boxes'].tolist()
    record['modes'][name] = mode


def gate(models, row):
    rgb = cache.load_rgb(row)
    score,features = models.router.gate(rgb)
    is_ng = score >= models.router.threshold
    return rgb,score,is_ng,features


@torch.inference_mode()
def inner(models, row, anchor):
    settings = models.settings
    rgb,_,is_ng,features = gate(models,row)
    gt = truth(row,rgb.shape[:2])
    record = image_record(row,gt,{})
    record['gate_ng'] = is_ng
    variants = conditions(settings)
    variants.update({f'{tag}/{policy}':(tag,point) for tag in settings['routes'] if tag.startswith(('T1_','T2_'))
                     for policy,point in anchor.items()})
    inf = ImageInference(models,rgb,features) if is_ng else None
    if inf is not None:
        inf.prepare_both_arms()
    for name,(tag,point) in variants.items():
        recipe = settings['routes'][tag]
        pred = inf.main(recipe,point) if is_ng else empty(rgb.shape[:2])
        betas = settings['betas']
        labels = inf.classify(pred,recipe,betas) if is_ng else [pred['classes']]*len(betas)
        capture(row,gt,record,name,pred,labels)
    return record


@torch.inference_mode()
def rescue_calibration(models, row, eligible, points, recipe, mode):
    if not any(eligible.values()):
        return dict(image_id=row['image_id'])
    rgb,_,is_ng,features = gate(models,row)
    assert is_ng
    gt = truth(row,rgb.shape[:2])
    record = image_record(row,gt,{})
    inf = ImageInference(models,rgb,features)
    for policy, enabled in eligible.items():
        if enabled:
            point = points[policy]
            pred = inf.fallback(recipe,point) if mode == 'R1' else inf.zoom(recipe,point)
            labels = inf.classify(pred,recipe,[point['beta']])
            capture(row,gt,record,policy,pred,labels)
    return record


def candidate_records(rows, policy):
    return [r for r in rows if policy in r.get('modes',{})]


def outer_recipe(settings, points, best, rescue, route, policy):
    if route in (FALLBACK,ZOOM):
        stage = rescue[policy]
        return settings['routes'][best],points[best][policy],stage['t_fallback'],stage['t_zoom'] if route == ZOOM else None
    return settings['routes'][route],points[route][policy],None,None


# 將已選定的條件應用於外折影像，記錄固定路線的結果。
@torch.inference_mode()
def outer(models, row, points, best, rescue, expected):
    rgb,score,is_ng,features = gate(models,row)
    assert score == expected['gate_score'] and is_ng == expected['gate_ng']
    gt = truth(row,rgb.shape[:2])
    output = image_record(row,gt,{})
    inf = ImageInference(models,rgb,features) if is_ng else None
    if inf is not None:
        inf.prepare_both_arms()
    output.update(gate_score=score,gate_ng=is_ng,product=inf.product if is_ng else None)
    for route in (*models.settings['routes'],FALLBACK,ZOOM):
        for policy in POLICIES:
            recipe,point,fallback,zoom = outer_recipe(models.settings,points,best,rescue,route,policy)
            name = f'{route}/{policy}'
            if is_ng:
                pred,labels,rescue_trace = inf.predict(recipe,point,fallback,zoom)
            else:
                pred = empty(rgb.shape[:2])
                labels,rescue_trace = [pred['classes']],dict(source='none',triggers=[])
            capture(row,gt,output,name,pred,labels)
            if route in (FALLBACK,ZOOM):
                output['modes'][name]['rescue'] = rescue_trace
    for k in ('image_id','gt_classes','tiny','gate_score','gate_ng','product'):
        assert output[k] == expected[k], (row['image_id'],k)
    for policy in POLICIES:
        assert output['modes'][f'{R0}/{policy}'] == expected['modes'][f'E1_B0_3seed_ROIv2/{policy}'], (row['image_id'],policy)
    return output


def timings(values):
    return dict(p50=float(np.median(values)),p95=float(np.quantile(values,.95)),raw_ms=list(values)) if values else None


@torch.inference_mode()
def benchmark(models, rows, by_gate, recipe, point, fallback, zoom):
    rng = np.random.default_rng(models.settings['seed'])
    samples = {}
    for ng in (False,True):
        pool = [r for r in rows if by_gate[r['image_id']] == ng]
        samples[ng] = [pool[i] for i in rng.choice(len(pool),64,replace=False)]

    def run(row,expected):
        torch.cuda.synchronize()
        start = time.perf_counter()
        rgb,_,is_ng,features = gate(models,row)
        torch.cuda.synchronize()
        stage1 = 1000*(time.perf_counter()-start)
        assert is_ng == expected
        trace = []
        if is_ng:
            inf = ImageInference(models,rgb,features)
            _,_,details = inf.predict(recipe,point,fallback,zoom)
            trace = details['triggers']
        torch.cuda.synchronize()
        return stage1,1000*(time.perf_counter()-start),trace

    for row in samples[True][:20]:
        run(row,True)
    torch.cuda.reset_peak_memory_stats()
    paths, rescue = {},{}
    for ng, sample in samples.items():
        first,total,triggers = zip(*(run(row,ng) for row in sample))
        paths['NG' if ng else 'OK'] = dict(stage1=timings(first),pipeline=timings(total),image_ids=[r['image_id'] for r in sample])
        if ng:
            for stage in ('R1','R2'):
                observed = [t for t,trace in zip(total,triggers) if stage in trace]
                rescue[stage] = dict(samples=len(observed),fraction=len(observed)/len(sample),pipeline=timings(observed))
    reserved = torch.cuda.max_memory_reserved()
    return dict(paths=paths,rescue=rescue,peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=reserved,
                gpu='NVIDIA L4',batch=1,warmup=20,independent_test_read=False,optimizer_updates=0)
