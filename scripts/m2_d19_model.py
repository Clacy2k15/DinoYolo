# 使用 D5 的 YOLO26 雙分支損失架構，建立 D19 的單類別前景分割模型。
"""D5's dual-tower YOLO26 loss with a single foreground class."""

import copy

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import E2ELoss, SegmentLoss26

from stage1_model import seed_all


# 供訓練和推論建立指定類別數、架構與裝置的分割模型。
def build(settings, device, weights, classes=1, initial=True, *, architecture=None):
    seed_all(settings['yolo_seed'])
    pretrained = YOLO(str(weights)).model.float() if weights is not None else None
    if architecture is None:
        architecture = copy.deepcopy(pretrained.yaml) if pretrained is not None else 'yolo26m-seg.yaml'
    model = SegmentationModel(architecture, ch=3, nc=classes, verbose=False)
    if initial and pretrained is not None:
        model.load(pretrained, verbose=False)
    original = model.model[0].conv
    layer = nn.Conv2d(4, original.out_channels, original.kernel_size, original.stride, original.padding,
                      groups=original.groups, bias=original.bias is not None)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :3].copy_(original.weight)
        if original.bias is not None:
            layer.bias.copy_(original.bias)
    model.model[0].conv = layer
    model.yaml['channels'] = 4
    model.args = get_cfg(overrides=dict(task='segment', epochs=settings['schedule_epochs'], imgsz=settings['size'],
                                       mask_ratio=2, overlap_mask=False, optimizer='AdamW', lr0=settings['lr0'],
                                       lrf=settings['lrf'], weight_decay=settings['weight_decay'],
                                       nbs=settings['effective_batch'], amp=True, nms=True))
    head = model.model[-1]
    head.end2end = False
    assert not head.end2end and all(getattr(head, f'one2one_cv{n}') is not None for n in (2, 3, 4))
    return model.to(device)


# 套用訓練需要的損失設定，使模型頭的標註規則一致。
def install_loss(model):
    model.criterion = model.init_criterion()
    assert isinstance(model.criterion, E2ELoss)
    branches = (model.criterion.one2many, model.criterion.one2one)
    for branch in branches:
        assert isinstance(branch, SegmentLoss26) and not branch.overlap


def loss_schedule(criterion, epoch):
    criterion.updates = epoch
    criterion.o2m = criterion.decay(epoch)
    criterion.o2o = criterion.total - criterion.o2m


# 解碼原始分割張量，產生用於後續定位的候選資訊。
@torch.inference_mode()
def decode_raw(model, image, allowed, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        (prediction, proto), _ = model(image)
    classes = model.model[-1].nc
    if classes != 1:
        order = [0, 1, 2, 3, *[4 + cls for cls in allowed], *range(4 + classes, prediction.shape[1])]
        prediction = prediction.index_select(1, torch.as_tensor(order, device=device))
    proto = proto[0] if isinstance(proto, tuple) else proto
    return prediction.float(), proto[0].float()
