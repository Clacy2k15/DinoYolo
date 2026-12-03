# D17 的凍結路由、共享分支前向計算與幾何 ROI 模型。
"""Frozen 4-channel routing, shared S/P forward, and the geometry ROI ablation."""

import copy
import math
import pickle

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

import m2_d11_run as common
from m2_d12_run import digest
from m2_d13_heads import load_finished
from m2_d15_model import Roi, build, crop_roi
from m2_d15_signals import Routing, cache, letterbox, tensor_image, truth
from m2_d16_model import RoiV2, continuous_candidates, fused_native, mask_box
from m2_d16_fusion import fuse
import m2_d5_yolo as yolo
from m2_d8_model import RoutedModel
import stage1_model as stage1
from m2_d17_geometry import reflect, restore_mask, unflip, zoom_box
from m2_d17_stage import CACHE, META, OUT, prior


# 將共用編碼器產生的訊號整理為產品路由和異常資訊。
class Router(Routing):
    def __init__(self, fold, base, source, encoder, decoder, inner_train, *, work_dir=None, data_dir=None):
        self.cfg, self.encoder = base, encoder
        self.products = source['products']
        pinned = source['models'][str(fold)]
        self.names = {index:name for name,index in self.products.items()}
        self.threshold = pinned['gate_threshold']
        self.A, self.B = decoder, copy.deepcopy(decoder)
        branch = f'F{fold}'
        work_dir = CACHE if work_dir is None else work_dir
        data_dir = cache.DATA if data_dir is None else data_dir
        weights = work_dir/'weights'/branch
        for model, name, step in ((self.A,'A',14500),(self.B,'B',{2:13050,3:14500}[fold])):
            saved = torch.load(weights/f'{name}.pt',map_location='cpu',weights_only=False)
            assert saved.get('step',saved.get('updates')) == step
            model.load_state_dict(saved['model'])
            model.eval().requires_grad_(False)
        self.head = common.head_model(torch).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(torch.load(weights/'D12_head.pt',map_location='cpu',weights_only=True))
        self.pil = stage1.Images(data_dir,[],base).transform
        frozen = work_dir/'d13'/branch
        with (frozen/'fusion.pkl').open('rb') as stream:
            self.fusion = pickle.load(stream)['G1_A_d12head']
        self.p1 = nn.Linear(768,len(self.names)).cuda().eval().requires_grad_(False)
        identity = dict(fold=fold,run_id='151b97c621bb2fb0080f238245b5c31219451fb07abff1758f43c47c0b937a03',
                        work='p1_448',ids=digest(common.ids(inner_train)),independent_test_read=False)
        load_finished(self.p1,frozen/'p1_448',identity)
        self.B_scale = pinned['B_norm']['scales']


def example(rgb, mask, box):
    x0,y0,x1,y1 = box
    height,width = rgb.shape[:2]
    w,h = x1-x0,y1-y0
    area = np.count_nonzero(mask)
    geometry = [math.log(area/(height*width)+1e-7),math.log(w/width+1e-6),math.log(h/height+1e-6),
                math.log((w+1)/(h+1)),area/(w*h+1e-6)]
    return crop_roi(rgb,mask,box),geometry


# 以局部特徵和幾何條件比較 ROI 分類效果。
class RoiV1g(Roi):
    def __init__(self, encoder, base, settings):
        super().__init__(encoder,base)
        assert base['target_layers'][-1] == 9
        self.settings = settings

    def features(self, examples):
        visual = super().features([crop for crop,_ in examples])
        geometry = np.asarray([g for _,g in examples],dtype=np.float32)
        assert visual.shape == (len(examples),1536)
        return np.column_stack((visual,geometry))

    def fit(self, rows, product_ids):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from threadpoolctl import threadpool_limits

        x,y,groups,products = [],[],[],[]
        for row in rows:
            if row['status'] == 'NG':
                rgb = cache.load_rgb(row)
                items,masks = truth(row,rgb.shape[:2])
                for item,mask in zip(items,masks,strict=True):
                    a,b,w,h = item['bbox_xywh']
                    x.append(example(rgb,mask,(a,b,a+w,b+h)))
                    y.append(item['class_id'])
                    groups.append(row['group_id'])
                    products.append(product_ids[row['category']])
        x = self.features(x)
        y,groups,products = map(np.asarray,(y,groups,products))

        def classifier(c):
            scale = ColumnTransformer([('visual',StandardScaler(),slice(0,1536)),
                                       ('geometry',StandardScaler(),slice(1536,1541))])
            return make_pipeline(scale,LogisticRegression(C=c,class_weight='balanced',max_iter=1500,tol=1e-6))

        results = {}
        with threadpool_limits(limits=2):
            for product, table in enumerate(self.tables):
                take = products == product
                assert set(y[take]) == set(table)
                if len(table) == 1:
                    continue
                features,tags,ids = x[take],y[take],groups[take]
                folds = min(5,len(set(ids)),max(len(set(ids[tags==label])) for label in table))
                cv = StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=self.settings['seed'])
                splits = list(cv.split(features,tags,ids))
                scores = {}
                for c in self.settings['roi_c']:
                    oof = np.full(len(tags),-1,dtype=int)
                    for train,val in splits:
                        assert not set(ids[train]) & set(ids[val])
                        tags_train = tags[train]
                        oof[val] = tags_train[0] if len(set(tags_train)) == 1 else classifier(c).fit(features[train],tags_train).predict(features[val])
                    assert np.all(oof >= 0)
                    scores[c] = float(np.mean([np.mean(oof[tags==label]==label) for label in table]))
                chosen = max(scores,key=scores.get)
                self.models[product] = classifier(chosen).fit(features,tags)
                results[str(product)] = dict(c=chosen,folds=folds,cv={str(c):score for c,score in scores.items()})
        return dict(samples=len(x),products=results)

    def probabilities(self, product, rgb, predictions):
        table = self.tables[product]
        count = len(predictions['scores'])
        if not count or len(table)==1:
            return np.ones((count,len(table)),dtype=np.float32)
        items = [example(rgb,mask,box) for mask,box in zip(predictions['masks'].cpu().numpy(),predictions['boxes'],strict=True)]
        fit = self.models[product]
        assert fit.classes_.tolist() == table
        return fit.predict_proba(self.features(items))


# 建立單張推論需要的凍結分支及分類頭。
class Models:
    def __init__(self, fold, settings, base, source, d16_settings, encoder, decoder, inner_train, source_id):
        self.settings = settings
        self.router = Router(fold,base,source,encoder,decoder,inner_train)
        self.roi = dict(v1=Roi(encoder,base),v1g=RoiV1g(encoder,base,settings),v2=RoiV2(encoder,base,d16_settings))
        for key,path in (('v1',CACHE/'d15'/f'F{fold}'/'roi.pkl'),('v2',CACHE/'d16'/f'F{fold}'/'roi_v2.pkl')):
            with path.open('rb') as stream:
                self.roi[key].models = pickle.load(stream)
        tag = f'F{fold}'
        folder = OUT/tag
        identity = dict(source_sha256=source_id,train_ids=digest(common.ids(inner_train)),fold=fold,**META)
        path, metadata = folder/'roi_v1g.pkl',folder/'roi_v1g.json'
        if metadata.is_file():
            evidence = common.read(metadata)
            assert evidence['identity'] == identity and common.sha(path) == evidence['sha256']
            with path.open('rb') as stream:
                self.roi['v1g'].models = pickle.load(stream)
        else:
            common.status(OUT,'roi_v1g_fitting',fold=fold,**META)
            evidence = self.roi['v1g'].fit(inner_train,self.router.products)
            assert evidence['samples'] == {2:533,3:520}[fold]
            common.atomic(path,lambda stream:pickle.dump(self.roi['v1g'].models,stream))
            common.save(metadata,dict(identity=identity,sha256=common.sha(path),**evidence))
        self.members = []
        for seed in (1,2,3):
            locked = source['legacy']['contexts'][f'{tag}_Y{seed}']['context']
            meta = locked['model']
            parent = build(seed,4,initial=False)
            parent.model[-1].end2end = False
            checkpoint,adapter = cache.ROOT/meta['checkpoint'],cache.ROOT/locked['adapters']
            assert common.sha(checkpoint) == meta['checkpoint_sha256'] and common.sha(adapter) == locked['adapters_sha256']
            parent.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'])
            model = RoutedModel(yolo,meta,parent)
            model.restore(torch.load(adapter,map_location='cpu',weights_only=False)['adapters'])
            model.shared.requires_grad_(False).eval()
            model.private.requires_grad_(False).eval()
            self.members.append(model)
        stage1.seed_all(1)

    @torch.inference_mode()
    def views(self, rgb, heat, product, flip, arms):
        table = self.roi['v1'].tables[product]
        batch = [tensor_image(*letterbox(rgb,[heat]))]
        if flip:
            batch.append(tensor_image(*letterbox(reflect(rgb),[reflect(heat)])))
        images = torch.stack(batch).cuda()
        decoded = {sp:[] for sp in arms}
        for model in self.members:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw = model.frozen(images)
                s = model.logits(raw['towers'],product,'S')
                p = model.logits(raw['towers'],product,'P') if True in arms else None
                boxes = model.head._get_decode_boxes(raw)
                logits = {sp:(s+p)*.5 if sp else s for sp in arms}
                dense = {sp:torch.cat((boxes,value.sigmoid(),raw['mask_coefficient']),1).float()
                         for sp,value in logits.items()}
            for sp,values in dense.items():
                for i in range(len(images)):
                    view = continuous_candidates(values[i:i+1],raw['proto'][i].float(),rgb.shape[:2],len(table),
                                                 self.settings['floor_member'],self.settings['long_side'])
                    decoded[sp].append(unflip(view) if i else view)
        return decoded

    def group(self, views, point):
        return fuse(views,[1.]*len(views),point['cluster_iou'])

    def labels(self, rgb, product, pred, roi, betas):
        model = self.roi[roi]
        probs = model.probabilities(product,rgb,pred) if any(betas) else None
        return [model.blend(product,pred,probs,b) for b in betas]

    def zoom(self, rgb, heat, product, recipe, point):
        h,w = rgb.shape[:2]
        aligned = cv2.resize(heat,(w,h),interpolation=cv2.INTER_LINEAR)
        bounds = zoom_box(aligned)
        x0,y0,x1,y1 = bounds
        patch = rgb[y0:y1,x0:x1]
        flip = recipe['tta'] and self.router.names[product] in self.settings['tta_products']
        proposals = self.views(patch,aligned[y0:y1,x0:x1],product,flip,(recipe['sp'],))[recipe['sp']]
        table = self.roi['v1'].tables[product]
        groups = sorted(self.group(proposals,point),key=lambda g:-g[0])
        result = fused_native(groups[:1],patch.shape[:2],table,1)
        if len(result['scores']):
            mask = restore_mask(result['masks'][0].cpu().numpy(),bounds,(h,w))
            result['masks'] = torch.as_tensor(mask[None],device='cuda')
            result['boxes'] = np.asarray([mask_box(mask)],dtype=np.float32)
        return result
