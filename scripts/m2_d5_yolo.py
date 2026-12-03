# D5 的 YOLO26 分割訓練、推論解碼和原圖座標評估。
"""Explicit paired YOLO26 segmentation loop and original-resolution evaluation."""
import copy
import gc
import hashlib
import math
import os
import shutil
from pathlib import Path
import time
import zlib
import base64
import numpy as np
import cv2
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import linear_sum_assignment
from m2_d5_common import ROOT,OUT,DATA,PLAN,YOLO_SEED,CONTEXT_OUT,CV_FOLD,TEACHER_SEED,RID,read,dump,sha,signature,split,ids_hash,run_id,event,torch_save,now,install_vendor_path,charge_updates,pause_requested,pause_saved,budget_reached,budget_saved
install_vendor_path()
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import ops,nms
from ultralytics.utils.torch_utils import ModelEMA
from stage1_model import seed_all,rng_state,restore_rng
from m2_d5_product import predicted_product,products,restrict_scores

CONFIDENCES=np.asarray([.001,.005,.01,.025]+[i/100 for i in range(5,100,5)]+[.975,.99],dtype=np.float64)


# 以一對一規則比對瑕疵候選與真值遮罩。
def matching(iou,gt_classes=None,pred_classes=None,threshold=.5):
    if not iou.size:
        return []
    valid=iou>=threshold
    if gt_classes is not None:
        valid &= np.asarray(gt_classes)[:,None]==np.asarray(pred_classes)[None,:]
    reward=np.where(valid,len(iou)+1+iou,0.)
    gi,pi=linear_sum_assignment(reward,maximize=True)
    return [(int(g),int(p)) for g,p in zip(gi,pi) if valid[g,p]]


def geometry(height,width,size=1024):
    ratio=min(size/height,size/width)
    new_h,new_w=round(height*ratio),round(width*ratio)
    top,left=round((size-new_h)/2-.1),round((size-new_w)/2-.1)
    return new_h,new_w,top,left,ratio


def annotation(row):
    return read(DATA/row['annotation_path'])


def original_truth(row):
    ann=annotation(row)
    masks=[]
    for instance in ann['instances']:
        mask=cv2.imread(str(DATA/instance['mask_path']),cv2.IMREAD_GRAYSCALE)>0
        assert int(mask.sum())==instance['area_pixels']
        masks.append(mask)
    return ann,np.stack(masks) if masks else np.zeros((0,ann['height'],ann['width']),dtype=bool)


# 將原始影像、框和遮罩轉成分割模型需要的資料欄位。
class SegData(Dataset):
    def __init__(self,data,method,repeat,fold,role,epoch=0,probe=False):
        self.data=data;self.method=method;self.epoch=epoch;self.seed=YOLO_SEED;self.role=role;self.probe=probe
        self.maps=None;self.scales=None
        self.predicted_products=[predicted_product(role,r['image_id']) for r in data] if not probe else [r['category'] for r in data]
        if method!='M0' and not probe:
            source='A' if method=='M1' else 'B'
            path=OUT/f'runtime/maps/{run_id(repeat,fold)}/{source}_{role}.npy'
            self.maps=np.load(path,mmap_mode='r')
            self.scales=read(OUT/f'inner/{run_id(repeat,fold)}/{source}_normalization.json')['scales']
            reference=read(path.with_suffix('.json'))['context']['ids']
            lookup={image_id:i for i,image_id in enumerate(reference)}
            self.map_indexes=[lookup[r['image_id']] for r in data]
            assert self.maps.shape==(len(reference),448,448)

    def __len__(self):
        return len(self.data)

    def __getitem__(self,index):
        row=self.data[index];ann=annotation(row)
        size=read(PLAN)['yolo']['imgsz']
        nh,nw,top,left,ratio=geometry(ann['height'],ann['width'],size)
        im=cv2.imread(str(DATA/row['image_path']),cv2.IMREAD_COLOR)
        assert im is not None and im.shape[:2]==(ann['height'],ann['width'])
        rgb=np.full((size,size,3),114,dtype=np.uint8)
        rgb[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)[...,::-1]
        rgb=rgb.transpose(2,0,1).astype(np.float32)/255.
        if self.method!='M0':
            amap=np.zeros((size,size),dtype=np.float32)
            if self.probe:
                raw=np.full((448,448),.25,dtype=np.float32)
            else:
                u=np.maximum(self.maps[self.map_indexes[index]],np.float32(0));raw=u/(u+np.float32(self.scales[self.predicted_products[index]]))
            amap[top:top+nh,left:left+nw]=cv2.resize(raw,(nw,nh),interpolation=cv2.INTER_LINEAR)
            rgb=np.concatenate((rgb,amap[None]))
        flip=False
        if self.role=='inner_train' and not getattr(self,'disable_augmentation',False):
            h=hashlib.sha256(f'{self.seed}:{self.epoch}:{row["image_id"]}'.encode()).digest()
            flip=int.from_bytes(h[:8],'little')<2**63
        if flip:
            rgb=rgb[...,::-1].copy()
        masks=[];boxes=[];classes=[];ids=[]
        sem=np.zeros((size//2,size//2),dtype=np.int64)
        for instance in ann['instances']:
            original=cv2.imread(str(DATA/instance['mask_path']),cv2.IMREAD_GRAYSCALE)
            original=(original>0).astype(np.uint8)
            transformed=np.zeros((size,size),dtype=np.uint8)
            transformed[top:top+nh,left:left+nw]=cv2.resize(original,(nw,nh),interpolation=cv2.INTER_NEAREST)
            if flip:
                transformed=transformed[:,::-1].copy()
            mask=cv2.resize(transformed,(size//2,size//2),interpolation=cv2.INTER_NEAREST)
            assert mask.any(),f'Training mask disappeared: {row["image_id"]}/{instance["instance_id"]}'
            x,y,w,h=instance['bbox_xywh']
            # Pixel-edge coordinates follow the actual rounded resize dimensions.
            x0,x1=left+x*nw/ann['width'],left+(x+w)*nw/ann['width']
            y0,y1=top+y*nh/ann['height'],top+(y+h)*nh/ann['height']
            if flip:
                x0,x1=size-x1,size-x0
            boxes.append([(x0+x1)/2/size,(y0+y1)/2/size,(x1-x0)/size,(y1-y0)/size])
            masks.append(mask);classes.append([instance['class_id']]);ids.append(instance['instance_id'])
            sem[mask>0]=instance['class_id']
        return dict(img=torch.from_numpy(np.ascontiguousarray(rgb)),masks=torch.from_numpy(np.stack(masks) if masks else np.zeros((0,size//2,size//2),dtype=np.uint8)),cls=torch.tensor(classes,dtype=torch.float32).reshape(-1,1),bboxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),sem_masks=torch.from_numpy(sem),index=index,image_id=row['image_id'],instance_ids=ids,original_shape=(ann['height'],ann['width']),product_id=products().index(self.predicted_products[index]),training_product_id=products().index(row['category']))


def collate(samples):
    result={key:torch.stack([s[key] for s in samples]) for key in ('img','sem_masks')}
    for key in ('masks','cls','bboxes'):
        result[key]=torch.cat([s[key] for s in samples])
    result['batch_idx']=torch.cat([torch.full((len(s['cls']),),i,dtype=torch.float32) for i,s in enumerate(samples)])
    for key in ('index','image_id','original_shape','product_id','training_product_id'):
        result[key]=[s[key] for s in samples]
    return result


def to_device(batch):
    return {k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


# 依指定隨機種子和設定建立可載入凍結權重的模型。
def build_model(seed,channels=3,initial=True):
    assert seed==YOLO_SEED and seed in (1,2,3)
    seed_all(seed)
    cache=OUT/f'provenance/initial_seed{seed}.pt'
    pretrained=YOLO(str(ROOT/read(PLAN)['yolo']['weights'])).model.float()
    model=SegmentationModel(copy.deepcopy(pretrained.yaml),ch=3,nc=69,verbose=False)
    if initial and cache.exists():
        state=torch.load(cache,map_location='cpu',weights_only=False)
        assert state['seed']==seed and state['pretrained_sha256']==sha(ROOT/read(PLAN)['yolo']['weights'])
        model.load_state_dict(state['state_dict'])
    else:
        model.load(pretrained,verbose=False)
        if initial:
            torch_save(cache,dict(state_dict=model.state_dict(),seed=seed,pretrained_sha256=sha(ROOT/read(PLAN)['yolo']['weights'])))
    del pretrained
    if channels==4:
        original=model.model[0].conv
        conv=nn.Conv2d(4,original.out_channels,original.kernel_size,original.stride,original.padding,groups=original.groups,bias=original.bias is not None)
        with torch.no_grad():
            conv.weight.zero_();conv.weight[:,:3].copy_(original.weight)
            if original.bias is not None:conv.bias.copy_(original.bias)
        model.model[0].conv=conv
        model.yaml['channels']=4
    model.args=get_cfg(overrides=dict(task='segment',epochs=read(PLAN)['yolo']['schedule_epochs'],imgsz=1024,mask_ratio=2,overlap_mask=False,optimizer='AdamW',lr0=.001,lrf=.01,weight_decay=.0005,nbs=16,amp=True,nms=True))
    model.model[-1].end2end=False
    model.names={c['class_id']:c['class_name'] for c in read(DATA/'classes.json')['classes']}
    return model.cuda()


@torch.no_grad()
def predict(model,batch,confidence=.001,amp=True):
    model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        raw=model(batch['img'])
    prediction,proto=raw[0]
    if isinstance(proto,tuple):proto=proto[0]
    if not getattr(model,'_product_restriction_disabled',False):
        prediction=restrict_scores(prediction.float(),batch['product_id'])
    predictions=nms.non_max_suppression(prediction.float(),confidence,.7,agnostic=False,max_det=300,nc=69,max_time_img=60.,end2end=False)
    result=[]
    for item,p in enumerate(predictions):
        shape=batch['original_shape'][item]
        p=p.clone();p[:,:4]=ops.scale_boxes(batch['img'].shape[2:],p[:,:4],shape)
        masks=ops.process_mask_native(proto[item].float(),p[:,6:].float(),p[:,:4],shape)
        keep=masks.amax((-2,-1))>0 if len(masks) else torch.zeros(0,dtype=torch.bool,device='cuda')
        p,masks=p[keep],masks[keep]
        order=sorted(range(len(p)),key=lambda i:(-float(p[i,4]),int(p[i,5]),*p[i,:4].tolist()))
        if order:
            order=torch.tensor(order,device='cuda');p,masks=p[order],masks[order]
        result.append(dict(scores=p[:,4].cpu().numpy(),classes=p[:,5].int().cpu().numpy(),boxes=p[:,:4].cpu().numpy(),masks=masks))
    return result


@torch.no_grad()
def pair_geometry(pred,truth):
    ng=len(truth);npred=len(pred['scores'])
    inter=np.zeros((ng,npred),dtype=np.float64)
    gt_area=truth.reshape(ng,-1).sum(1) if ng else np.zeros(0)
    if ng and npred:
        gt=torch.from_numpy(np.ascontiguousarray(truth)).to(pred['masks'].device).flatten(1).float()
        for start in range(0,npred,24):
            masks=pred['masks'][start:start+24].flatten(1).float()
            inter[:,start:start+len(masks)]=(gt@masks.T).round().cpu().numpy()
        del gt
    pred_area=pred['masks'].flatten(1).sum(1).cpu().numpy() if npred else np.zeros(0)
    union=gt_area[:,None]+pred_area[None,:]-inter
    return inter/np.maximum(union,1),inter/np.maximum(gt_area[:,None],1)


def record_metrics(geom,confidence,iou_threshold=.5,class_aware=False):
    indexes=np.flatnonzero(geom['scores']>=confidence)
    matrix=geom['iou'][:,indexes]
    matches=matching(matrix,geom['gt_classes'] if class_aware else None,geom['pred_classes'][indexes] if class_aware else None,iou_threshold)
    tp=len(matches);ng=len(geom['gt_classes']);n=len(indexes)
    coverage=np.zeros(ng)
    for g,p in matches:coverage[g]=geom['coverage'][g,indexes[p]]
    return dict(tp=tp,fp=n-tp,fn=ng-tp,ng=ng,predicted=n,alr=int(ng>0 and tp==ng),count_correct=int(n==ng),count_error=abs(n-ng),coverage=coverage.tolist(),matches=[(g,int(indexes[p])) for g,p in matches])


def aggregate(records,confidence,gate=False):
    tp=fp=fn=alr=ng_images=ok_images=ok_fp=ok_any=ctp=cfp=cfn=0
    for record in records:
        if gate and not record['gate_ng']:
            metrics=dict(tp=0,fp=0,fn=len(record['gt_classes']),alr=0)
            c=dict(tp=0,fp=0,fn=len(record['gt_classes']))
        else:
            metrics=record_metrics(record,confidence)
            c=record_metrics(record,confidence,class_aware=True)
        ctp+=c['tp'];cfp+=c['fp'];cfn+=c['fn']
        tp+=metrics['tp'];fp+=metrics['fp'];fn+=metrics['fn'];alr+=metrics['alr']
        if len(record['gt_classes']):ng_images+=1
        else:
            ok_images+=1;ok_fp+=metrics['fp'];ok_any+=int(metrics['fp']>0)
    return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/max(2*tp+fp+fn,1),recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),alr=alr/max(ng_images,1),alr_count=alr,ng_images=ng_images,ok_images=ok_images,ok_fp=ok_fp,ok_any_fp=ok_any,confidence=float(confidence),class_tp=ctp,class_fp=cfp,class_fn=cfn,class_f1=2*ctp/max(2*ctp+cfp+cfn,1),class_recall=ctp/max(ctp+cfn,1))


def choose_curve(curve,epoch):
    return max(curve,key=lambda m:(m['class_f1'],m['alr'],m['recall'],-m['fp'],-epoch,m['confidence']))


def selection_key(item):
    m=item['metric']
    return m['class_f1'],m['alr'],m['recall'],-m['fp'],-item['epoch'],m['confidence']


# 在原圖尺度回放資料並統計偵測和分類表現。
@torch.no_grad()
def evaluate(model,data,method,repeat,fold,role,gate_scores=None,save_masks=None,selection_confidence=None,on_pause=None,on_budget=None):
    ds=SegData(data,method,repeat,fold,role)
    ds.disable_augmentation=True
    loader=DataLoader(ds,batch_size=2,num_workers=2,pin_memory=True,collate_fn=collate)
    records=[];start=time.monotonic()
    for count,batch in enumerate(loader):
        if pause_requested():
            if on_pause:on_pause()
            pause_saved('outer_evaluation',None,run=run_id(repeat,fold),method=method,completed_images=len(records),evaluation_recomputed_on_resume=True)
        if budget_reached(training=role=='inner_val' and not getattr(model,'_final_evaluation',False)):
            if on_budget:on_budget()
            budget_saved('evaluation',None,run=run_id(repeat,fold),method=method,completed_images=len(records))
        batch=to_device(batch);outputs=predict(model,batch)
        for i,pred in enumerate(outputs):
            if selection_confidence is not None:
                keep=pred['scores']>=selection_confidence
                for key in ('scores','classes','boxes'):pred[key]=pred[key][keep]
                pred['masks']=pred['masks'][torch.as_tensor(keep,device='cuda')]
            idx=batch['index'][i];ann,truth=original_truth(data[idx]);iou,coverage=pair_geometry(pred,truth)
            record=dict(image_id=data[idx]['image_id'],category=data[idx]['category'],status=data[idx]['status'],group_id=data[idx]['group_id'],gt_classes=np.asarray([i['class_id'] for i in ann['instances']],dtype=np.int64),instance_ids=[i['instance_id'] for i in ann['instances']],pred_classes=pred['classes'],scores=pred['scores'],boxes=pred['boxes'],iou=iou,coverage=coverage,gate_ng=True if gate_scores is None else bool(gate_scores[idx]))
            record['predicted_product']=products()[batch['product_id'][i]]
            record['product_restriction_before_argmax_and_NMS']=True
            if save_masks:
                packed=[]
                for mask in pred['masks'].cpu().numpy():
                    packed.append(base64.b64encode(zlib.compress(np.packbits(mask).tobytes(),level=3)).decode())
                record['packed_masks']=packed;record['mask_shape']=list(truth.shape[1:])
            records.append(record)
        if (count+1)%50==0:
            event('yolo_inner_evaluation' if role=='inner_val' else 'yolo_outer_evaluation',run=run_id(repeat,fold),method=method,images=len(records),total=len(data),seconds=time.monotonic()-start)
    del loader,ds
    curve=[aggregate(records,float(c)) for c in CONFIDENCES]
    return records,curve,time.monotonic()-start


def train_yolo(repeat,fold,method,epoch_limit=None):
    from m2_d5_training import train
    return train(repeat,fold,method,epoch_limit)


def finalize_yolo(repeat,fold,method,cap):
    rid=run_id(repeat,fold)
    value=read(OUT/f'inner/{rid}/{method}_prefix_{cap:03d}.json')
    assert value['selection']['epoch']<=cap and sha(ROOT/value['checkpoint'])==value['checkpoint_sha256']
    dump(OUT/f'inner/{rid}/{method}_locked.json',dict(value,common_epoch_cap=cap))
    event('yolo_locked',run=rid,method=method,epochs=value['epochs'],common_epoch_cap=cap,selected_epoch=value['selection']['epoch'])
    return value
