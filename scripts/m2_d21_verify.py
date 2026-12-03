# D21 的兩階段前景驗證器與依影像分組的折外校準。
"""Two-stage foreground verification with image-group OOF calibration."""

from dataclasses import dataclass
import hashlib

import cv2
import numpy as np


FEATURES = ('b_mean', 'b_q90', 'b_max', 'b_contrast', 'a_mean', 'a_q90', 'a_contrast',
            'mask_prob_mean', 'log_area', 'log_s_wbf', 'vote_ratio', 'logit_dino_real')


# 整理候選的偵測、重疊與外觀資訊，作為驗證器輸入。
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


@dataclass
class Fit:
    model: object
    split_models: list
    assignments: dict
    summary: dict
    training: tuple | None = None

    def predict(self, features, group=None):
        if not len(features):
            return np.zeros(0)
        if group is None:
            fit = self.model
            assert fit is not None, 'The full verifier requires a locked inner selection'
        else:
            slot = self.assignments.get(group)
            if slot is None:  # No candidates for this validation group entered the fit.
                slot = int(hashlib.sha256(group.encode()).hexdigest(), 16) % len(self.split_models)
            fit = self.split_models[slot]
        return fit.predict_proba(features)[:, 1]

    def refit(self):
        from threadpoolctl import threadpool_limits

        x, labels, seed = self.training
        with threadpool_limits(limits=2):
            return classifier(self.summary['c'], seed, False).fit(x, labels)


def classifier(c, seed, balanced):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight='balanced' if balanced else None,
                         max_iter=1500, random_state=seed))


# 依影像分組建立折外分數，避免同張影像的候選跨入訓練和驗證。
def fit_grouped(x, labels, groups, settings, *, balanced):
    from sklearn.metrics import average_precision_score, log_loss
    from sklearn.model_selection import StratifiedGroupKFold
    from threadpoolctl import threadpool_limits

    x, labels, groups = np.asarray(x), np.asarray(labels, dtype=int), np.asarray(groups)
    assert len(x) == len(labels) == len(groups) and set(labels) == {0, 1} and np.isfinite(x).all()
    folds = (min(settings['verifier_folds'], *(len(set(groups[labels == y])) for y in (0, 1)))
             if balanced else settings['verifier_folds'])
    assert folds >= 2
    split = StratifiedGroupKFold(folds, shuffle=True, random_state=settings['verifier_seed'])
    batches = list(split.split(x, labels, groups))
    assignment, choices, models = {}, {}, {}
    for slot, (train, val) in enumerate(batches):
        held = set(groups[val])
        assert not (set(groups[train]) & held or set(assignment) & held)
        assert set(labels[train]) == {0, 1}
        assignment.update({str(group): slot for group in held})
    assert set(assignment) == set(groups)

    seed = settings['verifier_seed']
    with threadpool_limits(limits=2):
        for c in settings['verifier_c']:
            probability = np.full(len(x), np.nan)
            models[c] = []
            for tr, val in batches:
                model = classifier(c, seed, balanced).fit(x[tr], labels[tr])
                probability[val] = model.predict_proba(x[val])[:, 1]
                models[c].append(model)
            assert np.isfinite(probability).all()
            choices[c] = [float(log_loss(labels, probability)), float(average_precision_score(labels, probability))]
        best = min(choices, key=lambda c: (choices[c][0], -choices[c][1], c))
        model = classifier(best, seed, balanced).fit(x, labels) if balanced else None
    summary = dict(c=best, folds=folds, candidates=len(x), positives=int(labels.sum()), features=x.shape[1],
                   cv={str(c): values for c, values in choices.items()})
    return Fit(model, models[best], assignment, summary, None if balanced else (x, labels, seed))


# 擬合視覺分支所需的分類參數，供候選融合使用。
def fit_visual(models, rows, settings, stopped, progress):
    summaries, models_by_product = {}, {}
    rng = np.random.default_rng(settings['verifier_seed'])
    for product, name in models.router.names.items():
        refs = [row for row in rows if row['category'] == name]
        refs_ok = [row for row in refs if row['status'] == 'OK']
        examples, templates, groups, tags = [], [], [], []
        for row in refs:
            if stopped():
                raise InterruptedError('D21 visual verification paused')
            if row['status'] == 'OK':
                continue
            bgr, instances = models.load(row)
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            for item, mask in instances:
                x, y, w, h = item['bbox_xywh']
                examples.append(models.roi.example(rgb, mask, (x, y, x + w, y + h)))
                template = mask[y:y + h, x:x + w].astype(bool, copy=True)
                assert template.shape == (h, w) and template.any()
                templates.append(template)
                groups.append(row['group_id'])
                tags.append(1)
        assert templates and refs_ok
        b_maps = {}
        for pick, row in enumerate(rng.choice(refs_ok, 4 * len(templates), replace=len(refs_ok) < 4 * len(templates))):
            if stopped():
                raise InterruptedError('D21 visual verification paused')
            rgb = np.ascontiguousarray(models.read_image(row)[..., ::-1])
            height, width = rgb.shape[:2]
            template = templates[int(rng.integers(len(templates)))]
            gt_h, gt_w = template.shape
            h, w = min(height, gt_h), min(width, gt_w)
            if (h, w) != template.shape:
                template = cv2.resize(template.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.
            if pick < 2 * len(templates):
                if row['image_id'] not in b_maps:
                    _, tokens = models.router.gate(rgb)
                    b = models.router.b_map(tokens, product).copy()
                    peaks = []
                    for _ in range(2):
                        y, x = np.unravel_index(b.argmax(), b.shape)
                        peaks.append(((int(y) + .5) / b.shape[0], (int(x) + .5) / b.shape[1]))
                        b[max(0, y - 8):y + 9, max(0, x - 8):x + 9] = -1.
                    b_maps[row['image_id']] = peaks
                y, x = b_maps[row['image_id']][pick % 2]
                top = min(max(0, int(y * height) - h // 2), height - h)
                left = min(max(0, int(x * width) - w // 2), width - w)
            else:
                top, left = int(rng.integers(height - h + 1)), int(rng.integers(width - w + 1))
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[top:top + h, left:left + w] = template
            examples.append(models.roi.example(rgb, mask, (left, top, left + w, top + h)))
            groups.append(row['group_id'])
            tags.append(0)
        fit = fit_grouped(models.roi.features(examples)[:, :3072], tags, groups, settings, balanced=True)
        models_by_product[product] = fit.model
        summaries[name] = dict(fit.summary, hard_normals=2 * len(templates), random_normals=2 * len(templates))
        progress(name)
    return models_by_product, summaries
