# D17 翻轉、局部縮放與遮罩還原的原圖座標工具。
"""Original-space transformations for D17's on-the-fly views."""

import numpy as np


def reflect(image):
    return image[:, ::-1].copy()


# 將翻轉視角的結果映回原本座標系。
def unflip(proposals):
    return {**proposals, 'mask_probs': [reflect(mask) for mask in proposals['mask_probs']]}


def zoom_box(heat):
    height, width = heat.shape
    side = min(height, width, max(256, min(512, round(.5 * min(height, width)))))
    cy, cx = np.unravel_index(heat.argmax(), heat.shape)
    x = min(max(int(cx)-side//2, 0), width-side)
    y = min(max(int(cy)-side//2, 0), height-side)
    return x, y, x+side, y+side


# 以局部視角的位置把遮罩放回整張影像。
def restore_mask(local, bounds, shape):
    x0, y0, x1, y1 = bounds
    assert local.shape == (y1-y0, x1-x0)
    output = np.zeros(shape, dtype=local.dtype)
    output[y0:y1, x0:x1] = local
    return output


# 依視角數量與設定決定候選至少需要的票數。
def votes(point, views, settings):
    if 'vote_rule' in point:
        assert views in (3, 6)
        return settings['vote_rules'][point['vote_rule']][int(views == 6)]
    return point['min_votes']
