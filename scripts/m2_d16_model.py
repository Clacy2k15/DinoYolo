# D16 的候選解碼、原圖遮罩轉換與 ROIv2 分類。
"""Read-only YOLO candidate decoding and the D16 ROI head."""

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from m2_d15_model import Roi, empty
from m2_d15_signals import SIZE, cache, truth
from m2_d5_yolo import nms, ops


@torch.inference_mode()
def routed_candidates(model, image, product):
    with torch.autocast(image.device.type, dtype=getattr(model, 'inference_dtype', torch.bfloat16),
                        enabled=image.is_cuda):
        raw = model.frozen(image)
        classes = model.logits(raw['towers'], product, 'S').sigmoid()
        result = torch.cat((model.head._get_decode_boxes(raw), classes, raw['mask_coefficient']), 1)
    return result.float(), raw['proto'][0].float()


def continuous_candidates(raw, proto, shape, width, floor, long_side, *, size=SIZE):
    picked, indexes = nms.non_max_suppression(raw.clone(), floor, .6, agnostic=True, max_det=300,
                                              nc=width, max_time_img=60., end2end=False, return_idxs=True)
    rows = picked[0]
    grid = tuple(max(1, round(s * long_side / max(shape))) for s in shape)
    if not len(rows):
        return dict(scores=[], class_probs=[], mask_probs=[])
    native = ops.scale_boxes((size, size), rows[:, :4].clone(), shape)
    boxes = native * native.new_tensor([grid[1]/shape[1], grid[0]/shape[0]] * 2)
    probabilities = raw[0, 4:4+width, indexes[0].reshape(-1).long()].T
    probabilities /= probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)
    channels, ph, pw = proto.shape
    masks = []
    for start in range(0, len(rows), 24):
        logits = (rows[start:start+24, 6:] @ proto.reshape(channels, -1)).reshape(1, -1, ph, pw)
        scaled = ops.scale_masks(logits, grid)[0].sigmoid_()
        masks.extend(ops.crop_mask(scaled, boxes[start:start+len(scaled)]).cpu().numpy())
    return dict(scores=rows[:, 4].cpu().numpy(), class_probs=probabilities.cpu().numpy(), mask_probs=masks)


def mask_box(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    return [x, y, x+w, y+h]


# 把群組遮罩轉到原圖座標，讓框與遮罩使用一致的尺寸。
def fused_native(groups, shape, table, votes, threshold=0., *, device='cuda'):
    height, width = shape
    scores, boxes, masks, classes, counts = [], [], [], [], []
    for score, pixels, distribution, fallback, n in groups:
        if n < votes or score < threshold:
            continue
        mask = cv2.resize(pixels, (width,height), interpolation=cv2.INTER_LINEAR) >= .5
        if not mask.any():
            mask = cv2.resize(fallback.astype(np.uint8), (width,height), interpolation=cv2.INTER_NEAREST).astype(bool)
        if mask.any():
            scores.append(score)
            boxes.append(mask_box(mask))
            masks.append(mask)
            classes.append(distribution)
            counts.append(n)
    if not scores:
        return dict(empty(shape, len(table), device=device), votes=np.empty(0,dtype=int))
    return dict(scores=np.asarray(scores, dtype=np.float64), boxes=np.asarray(boxes, dtype=np.float32),
                masks=torch.as_tensor(np.stack(masks), device=device), class_probs=np.asarray(classes),
                classes=np.asarray(table)[np.asarray(classes).argmax(axis=1)],votes=np.asarray(counts))


# 依候選幾何建立 ROI 影像與對應資訊。
def crops(rgb, mask, box, scales):
    x0, y0, x1, y1 = box
    height, width = rgb.shape[:2]
    w, h = x1-x0, y1-y0
    area = np.count_nonzero(mask)
    geometry = [math.log(area/(height*width)+1e-7), math.log(w/width+1e-6), math.log(h/height+1e-6),
                math.log((w+1)/(h+1)), area/(w*h+1e-6)]
    values = []
    for minimum, factor in scales:
        side = max(minimum, math.ceil(factor*max(w, h)))
        x, y = math.floor((x0+x1-side)/2), math.floor((y0+y1-side)/2)
        sx0, sy0, sx1, sy1 = max(0,x), max(0,y), min(width,x+side), min(height,y+side)
        dest = (slice(sy0-y,sy1-y), slice(sx0-x,sx1-x))
        canvas = np.full((side,side,3),114,dtype=np.uint8)
        guide = np.zeros((side,side),dtype=np.float32)
        canvas[dest] = rgb[sy0:sy1, sx0:sx1]
        guide[dest] = mask[sy0:sy1, sx0:sx1]
        values.append((cv2.resize(canvas,(224,224)), cv2.resize(guide,(14,14),interpolation=cv2.INTER_AREA).ravel()))
    return values, geometry


# 使用凍結編碼器的區域特徵和產品別分類表辨識瑕疵。
class RoiV2(Roi):
    def __init__(self, encoder, base, settings, *, tables=None):
        super().__init__(encoder, base, tables=tables)
        self.settings = settings

    @torch.inference_mode()
    def features(self, examples):
        vectors = []
        limit = self.settings['roi_batch_limit'] // 2
        device = next(self.encoder.parameters()).device
        mean = torch.tensor(self.config['normalize_mean'], device=device)[None,:,None,None]
        std = torch.tensor(self.config['normalize_std'], device=device)[None,:,None,None]
        for start in range(0,len(examples),limit):
            batch = examples[start:start+limit]
            images, masks = zip(*(pair for scales,_ in batch for pair in scales))
            data = torch.as_tensor(np.stack(images), device=device).permute(0,3,1,2).float()/255.
            weights = torch.as_tensor(np.stack(masks), device=device)
            with torch.autocast(device.type, dtype=getattr(self, 'inference_dtype', torch.bfloat16),
                                enabled=device.type == 'cuda'):
                layers = self.encoder._get_intermediate_layers_not_chunked((data-mean)/std,n=self.settings['roi_layers'])
            values = []
            for tokens in layers:
                cls = tokens[:,0].float()
                patches = tokens[:,1+self.encoder.n_storage_tokens:].float()
                pooled = (patches*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-12)
                values.extend((F.normalize(cls),F.normalize(pooled)))
            visual = torch.cat(values,dim=1).reshape(len(batch),2,3072).mean(1).cpu().numpy()
            vectors.append(np.column_stack((visual,np.asarray([g for _,g in batch],dtype=np.float32))))
        return np.concatenate(vectors) if vectors else np.empty((0,3077),dtype=np.float32)

    def example(self, rgb, mask, box):
        return crops(rgb, mask, box, self.settings['roi_scales'])

    def fit(self, rows, product_ids):
        examples, labels, groups, products = [], [], [], []
        for row in rows:
            if row['status'] == 'OK':
                continue
            rgb = cache.load_rgb(row)
            items, masks = truth(row, rgb.shape[:2])
            for item, mask in zip(items,masks):
                x,y,w,h = item['bbox_xywh']
                examples.append(self.example(rgb,mask,(x,y,x+w,y+h)))
                labels.append(item['class_id'])
                groups.append(row['group_id'])
                products.append(product_ids[row['category']])
        x = self.features(examples)
        y, groups, products = map(np.asarray,(labels,groups,products))
        return dict(samples=len(x), products=self.fit_heads(x,y,groups,products))

    def fit_heads(self, x, y, groups, products):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from threadpoolctl import threadpool_limits

        def classifier(c):
            scales = ColumnTransformer([('visual',StandardScaler(),slice(0,3072)),
                                        ('geometry',StandardScaler(),slice(3072,3077))])
            return make_pipeline(scales, LogisticRegression(C=c,class_weight='balanced',max_iter=1500,tol=1e-6))

        summary = {}
        with threadpool_limits(limits=2):
            for product, table in enumerate(self.tables):
                select = products == product
                features, tags, ids = x[select], y[select], groups[select]
                assert set(tags) == set(table), (product, table, set(tags))
                if len(table) == 1:
                    summary[str(product)] = dict(c=None, labels=table, examples=int(select.sum()))
                    continue
                group_counts = [len(set(ids[tags==label])) for label in table]
                # Rare classes can belong to a single group. Their held-out recall is still counted.
                n = min(5, len(set(ids)), max(group_counts))
                assert n >= 2, (product, group_counts)
                splitter = StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=self.settings['roi_cv_seed'])
                splits = list(splitter.split(features,tags,ids))
                scores = {}
                for c in self.settings['roi_c']:
                    oof = np.full(len(tags),-1,dtype=int)
                    for train,val in splits:
                        assert not set(ids[train]) & set(ids[val])
                        available = np.unique(tags[train])
                        oof[val] = available[0] if len(available)==1 else classifier(c).fit(features[train],tags[train]).predict(features[val])
                    assert np.all(oof >= 0)
                    scores[c] = float(np.mean([np.mean(oof[tags==label]==label) for label in table]))
                best = max(scores,key=scores.get)
                self.models[product] = classifier(best).fit(features,tags)
                summary[str(product)] = dict(c=best, labels=table, examples=int(select.sum()), folds=n,
                                             cv={str(c):score for c,score in scores.items()})
        return summary

    def probabilities(self, product, rgb, predictions):
        count, table = len(predictions['scores']), self.tables[product]
        if not count or len(table) == 1:
            return np.ones((count,len(table)),dtype=np.float32)
        masks = predictions['masks'].cpu().numpy()
        examples = [self.example(rgb, mask, box) for mask,box in zip(masks,predictions['boxes'])]
        fit = self.models[product]
        assert fit.classes_.tolist() == table
        return fit.predict_proba(self.features(examples))
