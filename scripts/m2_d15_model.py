# D15 的產品路由 YOLO 分割，及以凍結的 DINOv3 特徵進行 ROI 分類。
"""Product-routed YOLO26 segmentation and frozen DINOv3 ROI classification."""

import copy
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import m2_d11_run as common
from m2_d5_product import install_loss
from m2_d5_yolo import nms, ops
from m2_d15_data import EPOCHS, SEED
from m2_d15_signals import SIZE, cache, truth
import stage1_model as stage1
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel


def build(seed, channels, initial):
    stage1.seed_all(seed)
    pretrained = YOLO(str(cache.ROOT / 'weights/yolo26m-seg.pt')).model.float()
    model = SegmentationModel(copy.deepcopy(pretrained.yaml), ch=3, nc=69, verbose=False)
    if initial:
        model.load(pretrained, verbose=False)
    del pretrained
    original = model.model[0].conv
    conv = nn.Conv2d(channels, original.out_channels, original.kernel_size, original.stride, original.padding,
                     groups=original.groups, bias=original.bias is not None)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :3].copy_(original.weight)
        if original.bias is not None:
            conv.bias.copy_(original.bias)
    model.model[0].conv = conv
    model.yaml['channels'] = channels
    model.args = get_cfg(overrides=dict(task='segment', epochs=EPOCHS, imgsz=SIZE, mask_ratio=2, overlap_mask=False,
                                       optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005, nbs=16, amp=True, nms=True))
    model.names = {c['class_id']: c['class_name'] for c in common.read(cache.DATA/'classes.json')['classes']}
    return model.cuda()


def setup_loss(model):
    model.model[-1].end2end = True
    model.criterion = model.init_criterion()
    branches = ['one2many', 'one2one']
    owners = install_loss(model)
    for name, owner in zip(branches, owners):
        branch = getattr(model.criterion, name)
        original = branch.assigner.forward

        def routed(scores, *args, before=original, route=owner, **kwargs):
            assert scores.shape[0] == len(route.allowed) and scores.shape[-1] == route.allowed.shape[-1]
            return before(scores.masked_fill(~route.allowed[:, None], 0), *args, **kwargs)

        branch.assigner.forward = routed


def classes_by_product():
    data = common.read(cache.DATA/'classes.json')
    assert tuple(data['products']) == tuple(sorted(data['products']))
    return [[row['class_id'] for row in data['classes'] if row['category'] == product]
            for product in data['products']]


def empty(shape, width=0, *, device='cuda'):
    return dict(scores=np.empty(0, dtype=np.float32), classes=np.empty(0, dtype=np.int64),
                boxes=np.empty((0, 4), dtype=np.float32),
                masks=torch.empty((0, *shape), dtype=torch.bool, device=device),
                class_probs=np.empty((0, width), dtype=np.float32))


# 取得候選分數、框與遮罩係數，供解碼及後處理使用。
@torch.inference_mode()
def raw_candidates(model, image, product, table):
    model.eval()
    model.model[-1].end2end = False
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prediction, proto = model(image)[0]
    if isinstance(proto, tuple):
        proto = proto[0]
    indexes = torch.as_tensor([0, 1, 2, 3, *[4+c for c in table[product]], *range(73, prediction.shape[1])], device='cuda')
    return prediction.index_select(1, indexes).float(), proto[0].float()


@torch.inference_mode()
def decode(raw, prototype, shape, classes, mode, floor=.001, *, size=SIZE):
    agnostic, overlap = {'class_aware': (False,.7), 'class_agnostic': (True,.6)}[mode]
    predictions, indices = nms.non_max_suppression(raw.clone(), floor, overlap, agnostic=agnostic, max_det=300,
                                                   nc=len(classes), max_time_img=60., end2end=False, return_idxs=True)
    picked = predictions[0]
    if not len(picked):
        return empty(shape, len(classes), device=prototype.device)
    native = ops.scale_boxes((size, size), picked[:, :4].clone(), shape)
    masks = ops.process_mask_native(prototype, picked[:, 6:].float(), native, shape).bool()
    select = masks.amax((-2,-1))
    out = picked[select]
    anchors = indices[0].reshape(-1)[select].long()
    probabilities = raw[0, 4:4+len(classes), anchors].T
    probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return dict(scores=out[:, 4].cpu().numpy(), classes=np.asarray(classes)[out[:, 5].long().cpu().numpy()],
                boxes=native[select].cpu().numpy(), masks=masks[select], class_probs=probabilities.cpu().numpy())


# 依候選框擷取對齊的局部區域，供 DINOv3 ROI 分類。
def crop_roi(rgb, mask, box):
    x0, y0, x1, y1 = box
    side = max(96, int(math.ceil(1.5*max(x1-x0, y1-y0))))
    x, y = int(math.floor((x0+x1-side)/2)), int(math.floor((y0+y1-side)/2))
    height, width = rgb.shape[:2]
    sx0, sx1, sy0, sy1 = max(0,x), min(width,x+side), max(0,y), min(height,y+side)
    canvas = np.full((side,side,3), 114, dtype=np.uint8)
    guide = np.zeros((side,side), dtype=np.uint8)
    dest = (slice(sy0-y, sy1-y), slice(sx0-x, sx1-x))
    canvas[dest] = rgb[sy0:sy1, sx0:sx1]
    guide[dest] = mask[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (224,224), interpolation=cv2.INTER_LINEAR), cv2.resize(
        guide.astype(np.float32), (14,14), interpolation=cv2.INTER_AREA).reshape(-1)


# 重用編碼器萃取瑕疵區域特徵，再交給對應的分類頭。
class Roi:
    def __init__(self, encoder, config, *, tables=None):
        self.encoder, self.config, self.models = encoder, config, {}
        self.tables = classes_by_product() if tables is None else tables

    @torch.inference_mode()
    def features(self, crops):
        saved = []
        for offset in range(0,len(crops),32):
            images, masks = zip(*crops[offset:offset+32])
            batch = np.asarray(images)
            data = torch.from_numpy(batch).cuda().permute(0,3,1,2).float()/255.
            mean = torch.tensor(self.config['normalize_mean'], device='cuda')[None,:,None,None]
            std = torch.tensor(self.config['normalize_std'], device='cuda')[None,:,None,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                tokens = self.encoder._get_intermediate_layers_not_chunked((data-mean)/std, n=[self.config['target_layers'][-1]])[0]
            cls, patches = tokens[:,0].float(), tokens[:,5:].float()
            weights = torch.from_numpy(np.stack(masks)).cuda()
            pooled = (patches*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-12)
            saved.extend(torch.cat((F.normalize(cls), F.normalize(pooled)),dim=1).cpu().numpy())
        return np.asarray(saved)

    def fit(self, rows, product_ids):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        vectors, labels, groups, products_used = [], [], [], []
        for row in rows:
            if row['status'] == 'OK':
                continue
            rgb = cache.load_rgb(row)
            items, masks = truth(row, rgb.shape[:2])
            boxes = [(x, y, x+w, y+h) for x,y,w,h in (item['bbox_xywh'] for item in items)]
            vectors.extend(self.features([crop_roi(rgb, mask, box) for mask,box in zip(masks,boxes)]))
            labels.extend(item['class_id'] for item in items)
            groups.extend([row['group_id']]*len(items))
            products_used.extend([product_ids[row['category']]]*len(items))
        x, y, ids, ps = map(np.asarray,(vectors,labels,groups,products_used))

        def model(c):
            return make_pipeline(StandardScaler(), LogisticRegression(C=c,class_weight='balanced',max_iter=1500,tol=1e-6))

        selection = {}
        for p, table in enumerate(self.tables):
            take = ps == p
            features, tags, keys = x[take], y[take], ids[take]
            assert set(tags) == set(table)
            if len(table) == 1:
                selection[str(p)] = dict(c=None, labels=table, examples=int(take.sum()))
                continue
            class_counts = np.unique(tags, return_counts=True)[1]
            nfolds = min(5,len(set(keys)),int(class_counts.max()))
            cv_protocol = (StratifiedGroupKFold(n_splits=nfolds,shuffle=True,random_state=SEED)
                           if nfolds >= 2 else LeaveOneGroupOut())
            split = list(cv_protocol.split(features,tags,keys))
            cv = {}
            for c in (.1,.3,1.,3.):
                oof = np.full(len(tags),-1,dtype=int)
                for train,val in split:
                    available = np.unique(tags[train])
                    oof[val] = available[0] if len(available)==1 else model(c).fit(features[train],tags[train]).predict(features[val])
                cv[c] = float(np.mean([np.mean(oof[tags==label]==label) for label in table]))
            choice = max(cv,key=cv.get)
            self.models[p] = model(choice).fit(features,tags)
            selection[str(p)] = dict(c=choice, labels=table, examples=int(take.sum()),
                                     cv={str(c):v for c,v in cv.items()})
        return dict(samples=len(x), products=selection)

    def probabilities(self, product, rgb, predictions):
        count = len(predictions['scores'])
        table = self.tables[product]
        if not count or len(table) == 1:
            return np.ones((count,len(table)),dtype=np.float32)
        masks = predictions['masks'].cpu().numpy()
        crops = [crop_roi(rgb, mask, box) for mask,box in zip(masks,predictions['boxes'])]
        fit = self.models[product]
        assert fit.classes_.tolist() == table
        return fit.predict_proba(self.features(crops))

    def blend(self, product, predictions, roi, beta):
        if not len(predictions['scores']) or beta == 0.:
            return predictions['classes']
        a = np.log(np.clip(predictions['class_probs'],1e-12,1.))
        b = np.log(np.clip(roi,1e-12,1.))
        return np.asarray(self.tables[product])[(a*(1-beta)+b*beta).argmax(axis=1)]
