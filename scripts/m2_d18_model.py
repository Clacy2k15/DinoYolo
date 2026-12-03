# D18 的 YOLO26 one-to-many 模型路徑、訓練目標和候選解碼。
"""Lock the YOLO26 one-to-many path, targets and D18 candidate decoding."""

import copy

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel

from m2_d5_product import MaskedBCE, ProductLoss, ProductSemantic
from m2_d15_model import classes_by_product


CLASSES = {'C69': 69, 'L1': 1}


# 依凍結架構建立預期的分割模型，供載入相容權重。
def build(settings, arm, device, weights=None, initial=True, training=True):
    from stage1_model import seed_all

    seed_all(settings['yolo_seed'])
    pretrained = YOLO(str(weights)).model.float() if weights is not None else None
    architecture = copy.deepcopy(pretrained.yaml) if pretrained is not None else 'yolo26m-seg.yaml'
    model = SegmentationModel(architecture, ch=3, nc=CLASSES[arm], verbose=False)
    if initial and pretrained is not None:
        model.load(pretrained, verbose=False)
    original = model.model[0].conv
    layer = nn.Conv2d(4, original.out_channels, original.kernel_size, original.stride,
                      original.padding, original.dilation, original.groups, original.bias is not None)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :3].copy_(original.weight)
        if original.bias is not None:
            layer.bias.copy_(original.bias)
    model.model[0].conv = layer
    model.yaml['channels'] = 4
    model.args = get_cfg(overrides=dict(task='segment', epochs=settings['epochs'], imgsz=settings['size'],
                                       mask_ratio=2, overlap_mask=False, nbs=settings['effective_batch'],
                                       optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005))
    model = model.to(device)
    prune(model, training)
    return model


# 停用 one-to-one 推論分支，保留本輪需要的 one-to-many 模型頭與訓練損失。
def prune(model, training):
    head = model.model[-1]
    head.end2end = False
    # In 8.4.210 end2end selects decode only; the presence of one2one_cv2
    # controls whether Detect.forward runs the second tower in either mode.
    criterion = model.init_criterion().one2many if training else None
    head.one2one_cv2 = head.one2one_cv3 = head.one2one_cv4 = None
    assert not head.end2end and head.cv2 is not None
    if not training:
        return
    if head.nc == 69:
        product = ProductLoss()
        criterion.bce = MaskedBCE(product)
        criterion.bcedice_loss = ProductSemantic(criterion.bcedice_loss, product)
        route, loss = criterion.assigner.forward, criterion.loss

        def routed(scores, *args, **kwargs):
            return route(scores.masked_fill(~product.allowed[:, None, :], 0), *args, **kwargs)

        def loss_for_product(predictions, batch):
            product.set_batch(batch)
            return loss(predictions, batch)

        criterion.assigner.forward = routed
        criterion.loss = loss_for_product
    model.criterion = criterion


# 整理分割預測的分數與遮罩，交給下游候選處理。
@torch.inference_mode()
def candidate(model, image, product, table):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        (prediction, proto), _ = model(image)
    nc = model.model[-1].nc
    if nc == 69:
        picks = [0, 1, 2, 3, *[4 + c for c in table[product]], *range(4 + nc, prediction.shape[1])]
        prediction = prediction.index_select(1, torch.as_tensor(picks, device=image.device))
    if isinstance(proto, tuple):
        proto = proto[0]
    return prediction.float(), proto[0].float()


def classification(roi, product, rgb, pred, betas):
    table = np.asarray(roi.tables[product])
    if not len(pred['scores']):
        return [np.empty(0, dtype=int) for _ in betas]
    probabilities = pred['class_probs']
    known = probabilities.sum(axis=1) > 0
    p = roi.probabilities(product, rgb, pred) if any(betas) or not known.all() else None
    result = []
    for beta in betas:
        selected = pred['classes'].copy()
        if beta:
            selected = roi.blend(product, pred, p, beta)
        if not known.all():
            selected[~known] = table[p[~known].argmax(axis=1)]
        result.append(selected)
    return result
