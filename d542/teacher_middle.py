"""Original candidate sequence through the contour, context and rescue decisions."""
from dataclasses import dataclass, replace
import cv2
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch.nn import functional as F
import numpy as np
from dinoyolo_candidates import Candidate, encode, decode
from dinoyolo_candidates.geometry import connected, isolated, iou, box
from dinoyolo_candidates.local import roi, whiten, classify
from dinoyolo_candidates.pipeline import _zoom, Result
from dinoyolo_candidates.selection import _repair, prepare, finish, Scene, Supplement, Review
from dinoyolo_candidates.bundle import load_models
from .scene import SceneModels
from .teacher_views import TileViews, confidence


@dataclass(frozen=True)
class Inputs:
    candidates: tuple
    pool: tuple
    calibrated: bool


def local_score(job,shape,maps,probs,prior,review):
    raw=decode(job["png"],shape)
    l,t,r,b=job["boxes"][1]
    mask=raw[t:b,l:r]
    local=[]
    for (x,y,u,v),views in zip(job["boxes"],maps,strict=True):
        for p in views:
            a=np.zeros(mask.shape,np.float32)
            a[y-t:v-t,x-l:u-l]=cv2.resize(p,(u-x,v-y))
            local.append(a)
    mean=np.mean(local,0)
    votes=[a>.5 for a in local]
    pair=float(np.mean([iou(votes[i],votes[j]) for i in range(4) for j in range(i)]))
    support=iou(mask,mean>.5)
    z=probs.mean((0,1))
    original=job["label"]
    z[original]+=.35
    z/=1.35
    label=int(z.argmax())
    agree=float(np.mean(probs.argmax(2)==label))
    quality=float(.42*job["score"]+.22*pair+.12*support+.14*z[label]+.10*agree)
    versions=[]
    smooth=cv2.GaussianBlur(mask.astype("float32"),(0,0),float(np.clip(.05*np.sqrt(mask.sum()),1,8)))
    for w in (1. if review else .68,):
        m=connected((w*mean+(1-w)*smooth)>=.45,mask)
        canvas=np.zeros(shape,bool)
        canvas[t:b,l:r]=m
        if iou(m,mask)<.25: canvas=raw
        versions.append(canvas if isolated(canvas,prior) else None)
    return versions[0],label,quality,pair,support


def residual(m,c,shape,priors):
    h,w = shape
    heat=m.copy()
    for prior in priors:
        old=cv2.resize(prior.astype("float32"),m.shape[::-1],interpolation=cv2.INTER_AREA)
        heat[cv2.dilate((old>.05).astype("uint8"),np.ones((5,5),"uint8"))>0]=0
    n,lab,stat,_=cv2.connectedComponentsWithStats((heat>=.45).astype("uint8"))
    options=[]
    for j in np.argsort(-stat[1:,4])[:5]+1:
        if stat[j,4]<4: continue
        pix=lab==j
        mask=cv2.resize(pix.astype("float32"),(w,h))>=.5
        if not isolated(mask,priors): continue
        weight=cv2.resize(pix.astype("float32"),(49,49),interpolation=cv2.INTER_AREA)
        probs=(c*weight[None]).sum((1,2))/max(.001,weight.sum())
        peak=heat[pix]
        quality=float(.35*peak.mean()+.25*peak.max()+.40*probs.max())
        options.append((quality,int(probs.argmax()),mask))
    return max(options,key=lambda x:x[0],default=None)


def job(candidate, quality, shape):
    return dict(label=candidate.label,png=candidate.png,score=quality,
                boxes=tuple(box(candidate.png,shape,s) for s in (2.25,3.75)))


def supplements(inputs,shape,models):
    options = []
    threshold = .055 if inputs.calibrated else .025
    for c in inputs.pool:
        value = confidence(models,c)
        if value>=threshold:
            options.append((value,Candidate.read(c)))
    chosen = []
    prior = [decode(c.png,shape) for c in inputs.candidates]
    for value,c in sorted(options,key=lambda v:-v[0]):
        m = decode(c.png,shape)
        if isolated(m,prior):
            prior.append(m)
            chosen.append(job(c,value,shape))
        if len(chosen)==2:
            break
    return chosen




class TeacherMiddle:
    def __init__(self,root,fold,gate):
        self.gate = gate
        self.views = TileViews(root,fold,gate)
        self.scene = SceneModels(root,fold,load_models(gate.encoder,fold))

    def local_scores(self,images,requests):
        """Share crop embeddings and the two expert heads between rescue and review."""
        for start in range(0,len(requests),4):
            block = requests[start:start+4]
            pairs = []
            for idx,request in block:
                image = images[idx]
                mask = decode(request["png"],image.size[::-1])
                pairs.extend(roi(image,mask,b,self.scene.local.transform) for b in request["boxes"])
            pixels,hints = (torch.stack(v) for v in zip(*pairs,strict=True))
            z,_ = self.scene._encode(pixels)
            z = whiten(z).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
            hint = F.avg_pool2d(hints[:,None].to(DEVICE),5,1,2)
            rgb = F.avg_pool2d(pixels.to(DEVICE),4)
            with autocast_context():
                a,_,b,_ = self.scene.local.heads["repair"](z,rgb,hint)
                c,d = self.views.heads["main"](z)
            weight = F.avg_pool2d(c[:,None].sigmoid(),4)
            p = (d.softmax(1)*weight).sum((2,3))/weight.sum((2,3)).clamp_min(.0001)
            classes = torch.stack([classify(b,a),p],1).cpu().numpy()
            masks = torch.stack([a[:,0],c.sigmoid()],1).half().float().cpu().numpy()
            for j,(idx,request) in enumerate(block):
                yield idx,request,masks[2*j:2*j+2],classes[2*j:2*j+2]

    @torch.inference_mode()
    def from_anchors(self,image,anchors,score,tokens):
        _,items,pool,active = self.views.predict_many([image],[anchors],[score],[tokens])[0]
        signals = Inputs(tuple(items),tuple(pool),active)
        return self.finish_many([image],[signals])[0]

    @torch.inference_mode()
    def finish_many(self,images,signals):
        if len(images)!=len(signals) or not 1<=len(images)<=12:
            raise ValueError("One to twelve forwarded images and corresponding signals required")
        keys = range(len(images))
        m,c,_ = self.scene.dense(images)
        tasks = [(i,det) for i in keys for det in signals[i].candidates]
        pred,votes = self.scene.predict_regions(tasks,images,False)
        extra = [[] for _ in keys]
        jobs = [(i,q) for i in keys for q in supplements(signals[i],images[i].size[::-1],self.views.models)]
        for i,q,masks,probs in self.local_scores(images,jobs):
            shape = images[i].size[::-1]
            prior = [decode(v.png,shape) for v in signals[i].candidates]
            mask,label,quality,_,_ = local_score(q,shape,masks,probs,prior,False)
            if mask is not None and quality>=.62:
                extra[i].append(Supplement(Candidate(label,encode(mask)),quality,int(not signals[i].calibrated)))

        cursor = 0
        checks = []
        prepared = {}
        for i,s in enumerate(signals):
            shape = images[i].size[::-1]
            stop = cursor+len(s.candidates)
            here = pred[cursor:stop]
            local_votes = tuple(votes[cursor:stop])
            cursor = stop
            best = max(extra[i],key=lambda v:v.quality,default=None)
            scene = Scene(shape,m[i].float().numpy(),c[i].float().numpy(),local_votes,tuple(extra[i]))
            initial,tentative = prepare(scene,s.candidates,here)
            if s.calibrated:
                # Residual extraction masks the repaired regions *before* the weak-mask filter.
                priors = [_repair(v,decode(v.png,shape),p,t)[1]
                          for v,p,t in zip(s.candidates,here,local_votes,strict=True)]
                if best is not None:
                    priors.append(decode(best.candidate.png,shape))
                option = residual(scene.heat,scene.probabilities,shape,priors)
                if option is not None and option[0]>=.55:
                    score,label,raw = option
                    checks.append((i,job(Candidate(label,encode(raw)),score,shape)))
            prepared[i] = (Scene(shape,None,None,()),initial,tentative)

        for i,q,masks,probs in self.local_scores(images,checks):
            scene,initial,tentative = prepared[i]
            prior = [decode(v.png,scene.shape) for v in initial]
            mask,label,quality,pair,support = local_score(q,scene.shape,masks,probs,prior,True)
            if mask is not None:
                review = Review(Candidate(label,encode(mask)),quality,pair,support,
                                not (signals[i].candidates or extra[i]))
                prepared[i] = (replace(scene,review=review),initial,tentative)

        zoom = _zoom(self.scene.local,prepared,images.__getitem__)
        results = []
        for i,(scene,initial,tentative) in prepared.items():
            reviewed,selected = finish(scene,tentative,zoom[i])
            results.append(Result(initial,reviewed,selected,zoom[i]))
        return results
