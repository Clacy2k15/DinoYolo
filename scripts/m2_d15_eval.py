# D15 以原圖座標做一對一比對，並使用內折結果選操作點。
"""Original-resolution one-to-one D15 evaluation and inner-only operating points."""

from collections import defaultdict
import math

import numpy as np
import torch

import m2_d11_run as common
from m2_d12_run import digest
from m2_d5_yolo import matching, pair_geometry
from m2_d15_model import decode, empty, raw_candidates
from m2_d15_signals import BLOCK, cache, letterbox, tensor_image, truth
from m2_d15_stage import OUT


MODES = ('class_aware', 'class_agnostic')
BETAS = (0., .25, .5, .75, 1.)
META = dict(independent_test_read=False)


# 重用完整的評估分段，以便中斷後從已完成項目接續。
def resumable(folder, rows, identity, observe, **state):
    result = []
    for offset in range(0,len(rows),BLOCK):
        if common.STOP:
            raise InterruptedError()
        subset = rows[offset:offset+BLOCK]
        path = folder / f'{offset:05}.json'
        if path.is_file():
            pack = common.read(path)
            values = pack['rows']
            assert pack['identity'] == identity and pack['rows_sha256'] == digest(values)
            assert pack['next_index'] == offset+len(subset)
        else:
            values = [observe(row, i) for i,row in enumerate(subset,offset)]
            common.save(path, dict(identity=identity, next_index=offset+len(subset), rows=values,
                                   rows_sha256=digest(values), **META))
        assert common.ids(values) == common.ids(subset)
        result.extend(values)
        if offset == 0 or offset//BLOCK % 4 == 0 or len(result) == len(rows):
            common.status(OUT, 'evaluation_checkpoint', saved=len(result), total=len(rows), **META, **state)
    return result


def image_record(row, gt, observed):
    items, masks = gt
    result = {key: row[key] for key in ('image_id', 'status', 'group_id', 'category')}
    labels = [i['class_id'] for i in items]
    tiny = [int(i['area_pixels']*1000 <= masks.shape[1]*masks.shape[2]) for i in items]
    result.update(gt_classes=labels, gt_count=len(labels), tiny=tiny)
    data = {}
    for mode,(pred, classes) in observed.items():
        iou, _ = pair_geometry(pred, masks)
        data[mode] = dict(scores=pred['scores'].tolist(), labels=[c.tolist() for c in classes], iou=iou.tolist())
    result['modes'] = data
    return result


def inner_rows(model, view, train_count, routing, rows, roi, input_channels, folder, identity, **state):
    @torch.inference_mode()
    def observe(row, i):
        j = train_count+i
        rgb = cache.load_rgb(row)
        gt = truth(row, rgb.shape[:2])
        route = view.product[j]
        results = {}
        if view.gate[j] >= routing.threshold:
            color, heat = view.image(j,input_channels)
            raw, proto = raw_candidates(model,tensor_image(color,heat)[None].cuda(),route,roi.tables)
            for mode in MODES:
                predicted = decode(raw,proto,rgb.shape[:2],roi.tables[route],mode)
                p = roi.probabilities(route,rgb,predicted)
                results[mode] = predicted,[roi.blend(route,predicted,p,beta) for beta in BETAS]
        else:
            for mode in MODES:
                predicted = empty(rgb.shape[:2])
                results[mode] = predicted,[predicted['classes'] for _ in BETAS]
        return image_record(row,gt,results)

    return resumable(folder,rows,identity,observe,**state)


# 在一對一配對結果上計算真陽性、誤報與漏檢。
def count(record, mode, beta, threshold):
    data = record['modes'][mode]
    stored = np.asarray(data['scores'])
    keep = np.flatnonzero(stored >= threshold)
    gt = np.asarray(record['gt_classes'])
    n = len(gt)
    iou = np.asarray(data['iou']).reshape(n,len(stored))[:,keep]
    pred = np.asarray(data['labels'][beta])[keep]
    located = matching(iou)
    correct = matching(iou,gt,pred)
    return np.asarray([len(located), len(correct), len(keep), n, int(n>0 and len(located)==n), int(n>0),
                       sum(record['tiny'][g] for g,_ in located), sum(record['tiny'][g] for g,_ in correct),
                       sum(record['tiny']), 1], dtype=np.int32)


def metrics(totals):
    tp, correct, proposed, gt, alr, ng, small, small_correct, tiny, images = list(map(int,totals))
    return dict(class_tp=correct, class_fp=proposed-correct, class_fn=gt-correct,
                class_f1=2*correct/max(proposed+gt,1), tp=tp,fp=proposed-tp,fn=gt-tp,
                localization_f1=2*tp/max(proposed+gt,1),recall=tp/max(gt,1),alr=alr/max(ng,1),
                fp_per_image=(proposed-tp)/max(images,1), tiny_loc_hits=small,tiny_class_hits=small_correct,
                tiny_total=tiny, images=images, ng_images=ng, gt=gt)


def key(metrics_):
    return (metrics_['class_f1'],metrics_['localization_f1'],metrics_['recall'],-metrics_['fp_per_image'])


# 掃描候選操作點並檢查其內折偵測或分類表現。
def points(rows, fp_cap):
    leading = {arm: {} for arm in ('base','ROI')}
    for mode in MODES:
        thresholds = sorted(set(x for r in rows for x in r['modes'][mode]['scores']),reverse=True)
        if thresholds:
            thresholds.insert(0,math.nextafter(thresholds[0],math.inf))
        else:
            thresholds = [1.]
        pos = {value:i for i,value in enumerate(thresholds)}
        events = np.zeros((len(thresholds),len(BETAS),10),dtype=np.int32)
        for row in rows:
            own = set(row['modes'][mode]['scores'])
            # The first event adds each image's ground truth and contributes zero detections.
            last = np.stack([count(row,mode,j,thresholds[0]) for j in range(len(BETAS))])
            events[0] += last
            for threshold in sorted(own,reverse=True):
                now = np.stack([count(row,mode,j,threshold) for j in range(len(BETAS))])
                events[pos[threshold]] += now-last
                last = now
        totals = events.cumsum(axis=0)
        for i,threshold in enumerate(thresholds):
            for beta in range(len(BETAS)):
                score = metrics(totals[i,beta])
                arm = 'base' if beta == 0 else 'ROI'
                # The ROI variant may choose beta=0 when the validation evidence favors it.
                arms = ('base','ROI') if arm == 'base' else ('ROI',)
                for policy,allowed in (('max_class_f1',True),('d10_fp_cap',score['fp']<=fp_cap)):
                    if not allowed:
                        continue
                    for candidate in arms:
                        old = leading[candidate].get(policy)
                        rank = (*key(score),threshold,-beta,int(mode=='class_aware'))
                        if old is None or rank > tuple(old['rank']):
                            leading[candidate][policy] = dict(mode=mode,beta=BETAS[beta],beta_index=beta,
                                threshold=threshold,inner=score,rank=list(rank))
    return leading


def apply_points(rows, locked):
    return np.stack([count(row,locked['mode'],locked['beta_index'],locked['threshold']) for row in rows])


def paired_interval(rows, target, reference, *, iterations=2000):
    rng = np.random.default_rng(20261126)
    buckets = defaultdict(list)
    for i,row in enumerate(rows):
        buckets[row['fold'],row['category'],row['status']].append(i)
    groups = [np.asarray(values) for values in buckets.values()]
    assert len({r['group_id'] for r in rows}) == len(rows)
    differences = []
    for _ in range(iterations):
        keys = np.concatenate([group[rng.integers(len(group),size=len(group))] for group in groups])
        differences.append(metrics(target[keys].sum(0))['class_f1']-metrics(reference[keys].sum(0))['class_f1'])
    return np.quantile(differences,[.025,.975]).tolist()
