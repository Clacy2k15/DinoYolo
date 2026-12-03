# D11 的影像級分類器、校準分割與判決門檻。
"""Fold-local image classification and threshold selection for D11."""

import numpy as np


def confusion(labels, decisions):
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(decisions, dtype=bool)
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2*tp/max(2*tp+fp+fn, 1),
                recall=tp/max(tp+fn, 1), precision=tp/max(tp+fp, 1), ok_fpr=fp/max(fp+tn, 1))


def rank(metrics):
    return metrics['f1'], metrics['recall'], -metrics['ok_fpr']


def point(scores, labels, cap=None):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=bool)
    if not np.isfinite(scores).all() or not labels.any() or labels.all():
        raise ValueError('Threshold selection requires finite scores and both labels')
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(scores)-1]
    tp = np.r_[0, np.cumsum(labels[order])[ends]]
    fp = np.r_[0, ends+1] - tp
    thresholds = np.r_[np.nextafter(ordered[0], np.float32(np.inf)), ordered[ends]]
    f1 = 2*tp/(labels.sum()+tp+fp)
    eligible = range(len(tp)) if cap is None else np.flatnonzero(fp <= cap)
    best = max(eligible, key=lambda j: (f1[j], tp[j], -fp[j], thresholds[j]))
    threshold = float(thresholds[best])
    return {'threshold': threshold, **confusion(labels, scores >= threshold)}


# 在當前折別內整理每次訓練與驗證所需的索引。
def partitions(rows, seed):
    # R1 F2/F3 have one image per group. Explicitly verify this before assignment.
    if len({r['group_id'] for r in rows}) != len(rows):
        raise ValueError('D11 requires explicit group assignment for a revised split')
    rng = np.random.default_rng(seed)
    assignment = np.full(len(rows), -1, dtype=int)
    for status in ('OK', 'NG'):
        offset = int(rng.integers(3))
        for category in sorted({r['category'] for r in rows if r['status'] == status}):
            indexes = rng.permutation([i for i, r in enumerate(rows)
                                       if r['status'] == status and r['category'] == category])
            assignment[indexes] = (np.arange(len(indexes)) + offset) % 3
            offset = (offset+len(indexes)) % 3
    assert set(assignment) == {0, 1, 2}
    assert all({r['status'] for r, part in zip(rows, assignment) if part == p} == {'OK', 'NG'}
               for p in range(3))
    return assignment


# 在指定訓練列擬合分類器，供後續驗證分數使用。
def fit(inputs, labels, balanced=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(inputs)
    model = LogisticRegression(C=1, class_weight='balanced' if balanced else None,
                               max_iter=1000, tol=1e-6).fit(scaler.transform(inputs), labels)
    if model.n_iter_.max() >= 1000:
        raise RuntimeError('D11 logistic regression failed to converge')
    coefficients = model.coef_[0]/scaler.scale_
    return dict(coefficients=coefficients.tolist(), bias=float(model.intercept_[0]-coefficients@scaler.mean_))


def score(inputs, model):
    return (np.asarray(inputs, dtype=np.float64)@model['coefficients'] + model['bias']).astype(np.float32)


# 依驗證分數與真值選擇門檻，套用指定的操作點限制。
def select(rows, features, legacy_threshold, seed):
    labels = np.array([r['status'] == 'NG' for r in rows])
    negatives = int((~labels).sum())
    assignment = partitions(rows, seed)
    specs = {'A': ('A',), 'CLS': ('CLS',)}
    if 'B' in features:
        specs.update(B=('B',), A_B=('A', 'B', 'B_peak'))
    for epoch in (5, 10, 20):
        head = f'head_{epoch}'
        specs.update({head: (head,), f'A_{head}': ('A', head)})
        if 'B' in features:
            specs[f'A_B_{head}'] = ('A', 'B', 'B_peak', head)
    arms = {'A_legacy': dict(inputs=['A'], threshold=legacy_threshold,
                            inner=confusion(labels, features['A'] >= legacy_threshold), cost=1)}
    arms['A_legacy']['selection'] = arms['A_legacy']['inner']
    for name, columns in specs.items():
        model = None
        if len(columns) == 1:
            scores = oof = features[columns[0]]
        else:
            x = np.column_stack([features[c] for c in columns])
            oof = np.empty(len(x), dtype=np.float32)
            for part in range(3):
                held = assignment == part
                oof[held] = score(x[held], fit(x[~held], labels[~held]))
            model = fit(x, labels)
            scores = score(x, model)
        calibrated = point(scores, labels)
        arms[name] = dict(inputs=list(columns), model=model, threshold=calibrated['threshold'], inner=calibrated,
                          selection=point(oof, labels), cost=('A' in columns)+('B' in columns)+
                          (0.1 if name == 'CLS' else 0.2 if any(c.startswith('head_') for c in columns) else 0),
                          caps={str(p): point(scores, labels, int(negatives*p)) for p in (0.005, 0.01, 0.02)})
    champion = max(arms, key=lambda k: (*rank(arms[k]['selection']), -arms[k]['cost']))
    return dict(champion=champion, arms=arms, group_assignment=dict(zip((r['group_id'] for r in rows), assignment.tolist())))


def decide(features, arm):
    inputs = arm['inputs']
    scores = (score(np.column_stack([features[c] for c in inputs]), arm['model'])
              if arm.get('model') else np.asarray(features[inputs[0]], dtype=np.float32))
    return scores, scores >= np.float32(arm['threshold'])
