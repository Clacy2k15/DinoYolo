# D13 的切分驗證、特徵融合校準與候選路線排序。
"""D13 split audit, fusion calibration and predeclared champion selection."""

from collections import defaultdict

import numpy as np

import m2_d11_policy as d11
import m2_d11_run as common
from m2_d12_run import digest


FOLDS = {
    2: ((2737, 416), (685, 103), (856, 130)),
    3: ((2733, 413), (686, 104), (859, 132)),
    4: ((2742, 415), (686, 106), (850, 128)),
    5: ((2737, 415), (687, 106), (854, 128)),
}
ROLES = ('inner_train', 'inner_val', 'val')
ROUTES = {
    'G0_A': (),
    'G1_A_d12head': (),
    'G2_A_prodnorm': (448,),
    'G3_PC560': (560,),
    'G4_PC672': (672,),
    'G5_Hybrid_A_PC672': (448, 672),
    'G5b_Hybrid_A_PC560': (448, 560),
}
CAPS = (.005, .01, .02)


def splits(data):
    root = data / 'splits'
    dev = common.read_rows(root / 'development.csv')
    by_id = {row['image_id']: row for row in dev}
    if (len(dev), len(by_id), sum(common.labels(dev))) != (4278, 4278, 649):
        raise ValueError('Unexpected Development manifest')
    properties = ('group_id', 'status', 'category', 'image_path')
    folds, outer = {}, set()
    for fold, counts in FOLDS.items():
        roles, seen = {}, set()
        for role, expected in zip(ROLES, counts):
            path = root / f'cv/repeat_1/fold_{fold}_{role}.csv'
            rows = common.read_rows(path)
            groups = {row['group_id'] for row in rows}
            if (len(rows), sum(common.labels(rows))) != expected or len(groups) != len(rows):
                raise ValueError(f'Unexpected cardinality in F{fold}/{role}')
            if seen & groups or any(
                tuple(row[k] for k in properties) != tuple(by_id[row['image_id']][k] for k in properties)
                for row in rows
            ):
                raise ValueError(f'Inconsistent Development identities in F{fold}/{role}')
            roles[role] = rows
            seen.update(groups)
        outside = {row['group_id'] for row in roles['val']}
        if outer & outside or len(seen) != len(dev):
            raise ValueError(f'Overlapping or incomplete F{fold}')
        outer.update(outside)
        folds[fold] = roles
    if len(outer) != 3419:
        raise ValueError('Unexpected number of outer image groups')
    return dev, folds


# 用正常影像估計分數的正規化參數。
def normal_stats(values, target, product_names):
    """Statistics are keyed by the labelled source product from inner-train OK."""
    stats = {}
    for product in product_names:
        subset = values[target == product]
        if len(subset) < 2 or not np.isfinite(subset).all():
            raise ValueError(f'Invalid OK reference distribution for {product}')
        q1, median, q3, q99 = np.quantile(subset, [.25, .50, .75, .99], axis=0)
        stats[str(product)] = [median.tolist(), (q3 - q1).tolist(), q99.tolist()]
    return stats


def normalize(scores, predicted, by_product):
    stats = np.asarray([by_product[str(product)] for product in predicted])
    median, iqr, q99 = stats.transpose(1, 0, 2)
    return np.column_stack(((scores - median) / (iqr + 1e-6),
                            scores / (scores + q99 + 1e-6)))


def stratified_groups(rows, seed):
    rng = np.random.default_rng(seed)
    pools = defaultdict(list)
    for index, row in enumerate(rows):
        pools[row['status'], row['category']].append(index)
    assignment = np.empty(len(rows), dtype=np.int8)
    for status in ('OK', 'NG'):
        cursor = 0
        for key, indexes in sorted(pools.items()):
            if key[0] != status:
                continue
            order = rng.permutation(indexes)
            assignment[order] = (np.arange(len(order)) + cursor) % 3
            cursor = (cursor + len(order)) % 3
    return assignment


def eligible_offsets(product, labels, minimum):
    return [int(p) for p in sorted(set(product))
            if min(sum((product == p) & labels), sum((product == p) & ~labels)) >= minimum]


def fit(x, product, y, kind, c, offsets, config):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    if kind == 'logistic':
        estimator = LogisticRegression(C=c, max_iter=1500, tol=1e-6).fit(scaled, y)
    else:
        estimator = HistGradientBoostingClassifier(
            learning_rate=.05, max_iter=80, max_depth=2, min_samples_leaf=20,
            l2_regularization=10., early_stopping=False, random_state=config['seed'],
        ).fit(scaled, y)
    result = dict(scaler=scaler, estimator=estimator, offsets={})
    if offsets:
        products = eligible_offsets(product, y, config['product_offset_min_per_label'])
        base = estimator.decision_function(scaled)
        penalty = 1 / config['product_offset_c']
        for p in products:
            idx = product == p
            bias = 0.
            for _ in range(16):
                probabilities = 1 / (1 + np.exp(-np.clip(base[idx] + bias, -32., 32.)))
                step = (np.sum(probabilities - y[idx]) + penalty * bias) / (
                    np.sum(probabilities * (1 - probabilities)) + penalty)
                bias -= step
                if abs(step) < 1e-8:
                    break
            result['offsets'][p] = float(bias)
    return result


def score(model, x, product):
    logits = model['estimator'].decision_function(model['scaler'].transform(x))
    return (logits + np.asarray([model['offsets'].get(int(p), 0.) for p in product])).astype(np.float32)


# 按照既定規則比較融合方案，並保留驗證過的設定。
def choose_fusion(x, product, rows, config, baseline=False):
    y = common.labels(rows)
    membership = stratified_groups(rows, config['seed'])
    candidates = [('logistic', c, offsets)
                  for c in config['logistic_c'] for offsets in (False, True)]
    candidates += [('gbdt', None, offsets) for offsets in (False, True)]
    if baseline:
        candidates = [('logistic', 1., False)]
    diagnostics = []
    for kind, c, offsets in candidates:
        oof = np.empty(len(y), dtype=np.float32)
        parts = []
        for part in range(3):
            val = membership == part
            model = fit(x[~val], product[~val], y[~val], kind, c, offsets, config)
            train_scores = score(model, x[~val], product[~val])
            oof[val] = score(model, x[val], product[val])
            threshold = d11.point(train_scores, y[~val])['threshold']
            parts.append(d11.confusion(y[val], oof[val] >= threshold)['f1'])
        diagnostics.append(dict(kind=kind, c=c, offsets=offsets,
                                pooled=d11.point(oof, y), held_partition_f1=parts))
    anchor = max((d for d in diagnostics if d['kind'] == 'logistic' and not d['offsets']),
                 key=lambda d: d11.rank(d['pooled']))
    allowed = [d for d in diagnostics if all(
        current >= reference for current, reference in zip(d['held_partition_f1'], anchor['held_partition_f1'])
    ) and d11.rank(d['pooled']) > d11.rank(anchor['pooled'])]
    selected = max([anchor, *allowed], key=lambda d: d11.rank(d['pooled']))
    model = fit(x, product, y, selected['kind'], selected['c'], selected['offsets'], config)
    values = score(model, x, product)
    return model, dict(selected=selected, comparison=diagnostics,
                       partitions=dict(zip((r['group_id'] for r in rows), membership.tolist())),
                       **operating_points(values, y))


# 以同一組校準資料計算各誤報限制對應的操作點。
def operating_points(values, y):
    current = d11.point(values, y)
    return dict(threshold=current['threshold'], inner=current,
                caps={str(cap): d11.point(values, y, int((~y).sum() * cap)) for cap in CAPS})


def rank_routes(pooled, latency, paired, limit):
    peak = {route: max(fold[route][label]['p95'] for fold in latency.values() for label in ('OK', 'NG'))
            for route in pooled}
    eligible = [route for route in pooled if peak[route] < limit]
    if not eligible:
        return dict(winner=None, eligible=[], worst_p95_ms=peak)
    max_f1 = max(pooled[k]['f1'] for k in eligible)
    best = next(k for k in eligible if pooled[k]['f1'] == max_f1)
    tied = [best]
    for route in eligible:
        if route == best:
            continue
        gap = max_f1 - pooled[route]['f1']
        interval = paired.get((best, route))
        if gap == 0 or (gap <= .0005 and interval and interval[0] < 0 < interval[1]
                       and min(-interval[0], interval[1]) >= .5 * max(-interval[0], interval[1])):
            tied.append(route)
    winner = max(tied, key=lambda route: (
        pooled[route]['recall'], -pooled[route]['ok_fpr'], -peak[route]))
    return dict(winner=winner, eligible=eligible, worst_p95_ms=peak, tied=tied)
