"""Single 1120 encoding for two fine heads, three-branch localization and R1 classification."""
from pathlib import Path
import json
import cv2
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
import numpy as np
from dinoyolo_candidates import Candidate, decode, encode
from dinoyolo_candidates.geometry import box, iou, connected, isolated
from dinoyolo_candidates.local import roi
from .gate import verified
from .localization import Fine
from .teacher_views import score
from .final import FinalModels


def posterior(c,region):
    w=cv2.resize(region.astype("float32"),c.shape[:0:-1],interpolation=cv2.INTER_AREA)
    return (c*w[None]).sum((1,2))/max(1.e-8,w.sum())

def generate(m,c,shape,previous):
    proposals=[]
    coarse=[(cv2.resize(decode(u["png"],shape).astype("float32"),m.shape[::-1],interpolation=cv2.INTER_AREA)>.5,u) for u in previous]
    for cut in (.46,.24,.68):
        n,idx,stats,_=cv2.connectedComponentsWithStats((m>=cut).astype("uint8"))
        for j in np.argsort(-stats[1:,4])[:12]+1:
            x,y,w,h,a=map(int,stats[j])
            if a<4 or a>.6*m.size: continue
            region=idx==j
            z=m[region]
            if z.max()<.4: continue
            prob=posterior(c,region)
            rank=z.mean()*.3+z.max()*.25+prob.max()*.25+.2*float(cut==.46)
            proposals.append((rank,region,prob,(x,y,w,h,a),cut))
    accepted=[]
    for _,region,prob,box,cut in sorted(proposals,key=lambda v:-v[0]):
        if not isolated(region,accepted): continue
        accepted.append(region)
        x,y,w,h,a=box
        z=m[region]
        rim=(cv2.dilate(region.astype("uint8"),np.ones((5,5),"uint8"))>0)&~region
        best,old=max(((iou(region,u),o) for u,o in coarse),key=lambda t:t[0],default=(0,None))
        back=prob if old is None or best<.10 else np.array(old["prob"])
        lab=int(prob.argmax())
        label=int((.65*prob+.35*back).argmax())
        wgt=float(prob[label])
        tight=connected(m>.68,region)
        broad=connected(m>.26,region)
        density=float(iou(tight,broad))
        feat=[cut,np.log(a/m.size),abs(np.log(w/h)),a/(w*h),float(x*y==0 or x+w==m.shape[1] or y+h==m.shape[0]),
              z.mean(),z.max(),z.std(),m[rim].mean(),m.max()-z.max(),density,wgt,prob.max()-np.sort(prob)[-2],
              best,back[label]*best,float(label==lab),best*(label==back.argmax()),float(z.max()*wgt)]
        # Interpolate the continuous probability field onto original pixels.
        roi=cv2.dilate(region.astype("uint8"),np.ones((9,9),"uint8"))>0
        field=cv2.resize(np.where(roi,m,0),shape[::-1])
        native=cv2.resize(region.astype("float32"),shape[::-1])>.5
        mask=connected(field>=cut,native)
        if not mask.any(): mask=native
        yield dict(feat=list(map(float,feat)),label=label,raw=lab,area=float(a/m.size),peak=float(z.max()),
                   conf=wgt,agreement=float(best),stable=density),mask
        if len(accepted)>=6: break

def adjust(old,m,c):
    shape=old.shape
    h,w=shape
    native=cv2.resize(m,(w,h))
    a=native[old]
    x,y,u,v=cv2.boundingRect(old.astype("uint8"))
    pad=max(12,round(max(u,v)*.35))
    sl=np.s_[max(0,y-pad):y+v+pad,max(0,x-pad):x+u+pad]
    raw=old[sl]
    field=native[sl]
    local=connected(field>=.46,raw)
    support=iou(local,raw)
    soft=cv2.GaussianBlur(raw.astype("float32"),(0,0),float(np.clip(.055*np.sqrt(raw.sum()),1,9)))
    versions=[]
    for weight,cut in ((.45,.50),(.65,.50),(.55,.42),(.55,.58)):
        selected=connected((1-weight)*soft+weight*field>=cut,raw)
        mask=np.zeros_like(old)
        mask[sl]=selected
        versions.append(mask if iou(raw,selected)>.40 else old)
    prob=posterior(c,old)
    return dict(heat=float(a.mean()),peak=float(a.max()),support=support,ratio=float(local.sum()/raw.sum()),
                label=int(prob.argmax()),top=float(prob.max())),versions


def expand(c,shape):
    x,y,u,v=c.png[:4]
    full=decode(c.png,shape)
    area=int(full.sum())
    scale=np.sqrt(area)
    gap=round(.22*scale)+3
    sl=np.s_[max(y-gap,0):v+gap,max(x-gap,0):u+gap]
    mask=full[sl].astype(np.uint8)
    curves,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    points=np.concatenate(curves)
    a,b=cv2.minAreaRect(points)[1]
    perimeter=sum(cv2.arcLength(t,True) for t in curves)
    compact=4*np.pi*area/max(perimeter**2,1)
    thin=min(a,b)<.3*max(a,b) or compact<.25
    if thin:
        return c
    radius = max(.65,min(6,.018*scale))
    grown = cv2.distanceTransform(1-mask,cv2.DIST_L2,5)<=max(1,round(radius))
    if grown.sum()>1.38*area:
        return c
    full[sl] = grown
    return Candidate(c.label,encode(full))


class TeacherTail:
    def __init__(self,root,fold,chain):
        self.chain = chain
        self.fold = fold
        cfg = json.loads((Path(root)/"review.json").read_bytes())[str(fold)]
        self.verifiers = cfg["verifiers"]
        self.heads = []
        for state in verified(root,f"fine{fold}.pt",cfg["digest"]):
            net = Fine()
            net.load_state_dict(state)
            self.heads.append(net.eval().requires_grad_(False).to(DEVICE,memory_format=torch.channels_last))
        self.final = FinalModels(chain.gate.encoder,root)
        self.last_confidences = []

    def close(self):
        self.final.close()

    def zoom(self,image,mask,label):
        png = encode(mask)
        shape = mask.shape
        side = max(png[2]-png[0],png[3]-png[1])
        boxes = [box(png,shape,max(s,t*min(shape)/side)) for s,t in ((1.7,.15),(2.5,.25),(4.,.45))]
        pairs = [roi(image,mask,r,self.chain.scene.local.transform) for r in boxes]
        pixels,hints = (torch.stack(q) for q in zip(*pairs,strict=True))
        m,c,q = self.chain.review.experts(pixels,hints)
        if c.mean((0,1))[label]<=.55 or (c.argmax(2)==label).mean()<=.75:
            return False,False
        l,t,r,b = boxes[-1]
        prior = mask[t:b,l:r]
        fields = []
        for (x,y,u,v),maps in zip(boxes,m,strict=True):
            a = np.zeros(prior.shape,np.float32)
            mean = np.average(maps,axis=0,weights=[.40,.35,.25]).astype("float32")
            a[y-t:v-t,x-l:u-l] = cv2.resize(mean,(u-x,v-y))
            fields.append(a>=.5)
        pair = np.mean([iou(fields[j],fields[(j+1)%3]) for j in range(3)])
        support = np.mean([iou(a,prior) for a in fields])
        return True,bool(pair>.55 and support>.55 and q.mean()>.55)

    def candidates(self,m,c,shape,previous,verifier):
        pool = []
        for desc,mask in generate(m,c,shape,previous):
            if mask.any():
                pool.append((score(verifier,desc["feat"]),desc["label"],mask))
        return sorted(pool,key=lambda a:-a[0])

    def first(self,image,regions,m,c):
        shape = image.size[::-1]
        old = [decode(v.png,shape) for v in regions.items]
        result = []
        for item,prior in zip(regions.items,old,strict=True):
            r,versions = adjust(prior,m,c)
            if .35<r["support"]<.80 and r["heat"]>.40 and r["label"]==item.label and r["top"]>.60:
                item = Candidate(item.label,encode(versions[3 if r["ratio"]>=.75 else 0]))
            result.append(item)
        for value,label,mask in self.candidates(m,c,shape,regions.proposals,self.verifiers[0]):
            if value<.01:
                break
            if not isolated(mask,old):
                continue
            reliable,local = self.zoom(image,mask,label)
            if reliable and (value>=.50 or local):
                result.append(Candidate(label,encode(mask)))
                break
        return result

    def second(self,image,regions,items,m,c):
        shape = image.size[::-1]
        labels = {v.label for v in items}
        out = [expand(v,shape) for v in items]
        if labels:
            old = [decode(v.png,shape) for v in items]
            for value,label,mask in self.candidates(m,c,shape,regions.proposals,self.verifiers[1]):
                if value<.35:
                    break
                if label in labels and isolated(mask,old):
                    out.append(Candidate(label,encode(mask)))
                    break
        return out

    @torch.inference_mode()
    def predict(self,image,regions,margin,folds=None,*,mark=None):
        plan = (self.fold,)*4 if folds is None else tuple(folds)
        if len(plan)!=4 or plan[0]!=self.fold or any(v not in range(1,6) for v in plan):
            raise ValueError("Model configuration")
        if not regions.items and margin<1.5:
            self.last_confidences = []
            return [],[],[]
        x,rgb = self.final.dense(image)
        z = (x.to(FAST_DTYPE)/18).contiguous(memory_format=torch.channels_last)
        small = rgb.to(DEVICE).float()
        with autocast_context():
            pairs = [net(z,small) for net in self.heads]
        maps = [(m[0].sigmoid().half().float(),c[0].softmax(0).half().float()) for m,c in pairs]
        first = self.first(image,regions,*(v.cpu().numpy() for v in maps[0]))
        mixed = [(.65*v+.35*u).half().float().cpu().numpy() for u,v in zip(*maps,strict=True)]
        second = self.second(image,regions,first,*mixed)
        if mark:
            mark("refine")
        if not second:
            self.last_confidences = []
            return first,second,[]
        rows = [v.record() for v in second]
        labels = [v.label for v in second]
        masks,_ = self.final.locator.predict(rows,labels,image.size[::-1],plan,x,rgb)
        if mark:
            mark("locator")
        desc = self.final.descriptors(np.asarray(image),image,rows)
        new,_,confs = self.final.classifier.predict(labels,[self.fold]*len(labels),*desc,return_probs=True)
        self.last_confidences = [float(c) for c in confs]
        return first,second,[Candidate(int(v),tuple(p)) for v,p in zip(new,masks,strict=True)]
