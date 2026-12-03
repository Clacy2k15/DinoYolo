# 在壓縮的遮罩機率網格上執行 Mask-WBF，讓每個成員對一群候選最多投一票。
"""Deterministic, single-vote Mask-WBF on the compact probability grid."""

from dataclasses import dataclass, field

import numpy as np


# 用遮罩的交集與聯集衡量兩個候選的重疊。
def mask_iou(a, b):
    intersection = np.count_nonzero(a & b)
    return intersection / max(np.count_nonzero(a | b), 1)


# 保存群組投票及其對應的遮罩資訊，供後續融合。
@dataclass
class Cluster:
    total: float
    pixels: np.ndarray
    classes: np.ndarray
    fallback: np.ndarray
    members: set = field(default_factory=set)
    seed_pixels: np.ndarray | None = None
    max_pixels: np.ndarray | None = None

    def representative(self):
        mask = self.pixels >= self.total * .5
        return mask if mask.any() else self.fallback


# 按分數處理候選並依遮罩重疊加入群組，最後融合各成員的預測。
def fuse(predictions, weights, threshold, *, mask_variants=False):
    """Each input holds scores, class_probs and bounded continuous mask_probs."""
    proposals = sorted((-float(score) * weights[member], member, index)
                       for member, pred in enumerate(predictions)
                       for index, score in enumerate(pred['scores']))
    clusters = []
    for negative, member, index in proposals:
        weight = -negative
        data = predictions[member]
        pixels = data['mask_probs'][index]
        mask = pixels >= .5
        if not mask.any():
            continue
        classes = data['class_probs'][index]
        eligible = [(mask_iou(mask, c.representative()), -i)
                    for i, c in enumerate(clusters) if member not in c.members]
        overlap, position = max(eligible, default=(0., 0))
        if overlap >= threshold:
            result = clusters[-position]
            result.total += weight
            result.pixels += weight * pixels
            result.classes += weight * classes
            result.members.add(member)
            if mask_variants:
                np.maximum(result.max_pixels, pixels, out=result.max_pixels)
        else:
            seed = pixels if mask_variants else None
            clusters.append(Cluster(weight, weight * pixels, weight * classes, mask, {member},
                                    seed, pixels.copy() if mask_variants else None))
    denominator = sum(weights)
    output = []
    for c in clusters:
        mean = c.pixels / c.total
        base = (c.total / denominator, mean, c.classes / c.total, c.fallback, len(c.members))
        if mask_variants:
            base += ({'weighted_mean': mean, 'best_member': c.seed_pixels, 'max_member': c.max_pixels,
                      'mean_max_half': .5 * mean + .5 * c.max_pixels},)
        output.append(base)
    return output
