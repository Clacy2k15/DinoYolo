"""D240. Reuse the tile decoder outputs, scene codes and three local heads."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch.nn import functional as F
from dinoyolo_candidates import Candidate, encode, decode
from dinoyolo_candidates.geometry import box, iou, connected, isolated
from dinoyolo_candidates.local import roi, whiten
from .teacher_views import mosaic, vote, score


def extract(shape,m,c,tiles):
    g=cv2.resize(m,(200,200))
    p,s=[mosaic(a) for a,b in tiles]
    field=.50*g+.20*p+.30*s
    options=[]
    for src,heat,cut in [(0,field,.46),(1,g,.45),(2,.35*p+.65*s,.45),(3,field,.25)]:
        n,idmap,st,_=cv2.connectedComponentsWithStats((heat>=cut).astype("uint8"))
        for j in np.argsort(-st[1:,4])[:12]+1:
            x,y,w,h,area=map(int,st[j])
            if area<3 or area>20000: continue
            region=idmap==j
            peak=float(heat[region].max())
            if peak<.4: continue
            wgt=cv2.resize(region.astype("float32"),c.shape[:0:-1],interpolation=cv2.INTER_AREA)
            probs=[(c*wgt[None]).sum((1,2))/max(wgt.sum(),1e-8)]+[vote(region,b) for _,b in tiles]
            prob=.5*probs[0]+.2*probs[1]+.3*probs[2]
            lab=int(prob.argmax())
            vals=[a[region] for a in (g,p,s)]
            mean=float(field[region].mean())
            if mean<.12: continue
            rank=mean+.25*float(prob[lab])+.05*(src==0)
            feat=[mean,peak,float(np.log(area/40000)),area/(w*h),abs(np.log(w/h)),float(prob[lab])]
            for u,v in zip(vals,probs):
                feat.extend([u.mean(),u.max(),v[lab],v.argmax()==lab])
            options.append((rank,region,dict(src=src,label=lab,prob=prob.tolist(),feat=list(map(float,feat)))))
    keep=[]
    output=[]
    for _,m,obj in sorted(options,key=lambda z:-z[0]):
        if any(np.count_nonzero(m&a)>.38*np.count_nonzero(m|a) for a in keep): continue
        keep.append(m)
        native=cv2.resize(m.astype("float32"),shape[::-1])>=.5
        if not native.any(): continue
        obj["png"]=encode(native)
        output.append(obj)
        if len(keep)==5: break
    return output


def region(job,m,c,q,shape):
    prior=decode(job["png"],shape)
    l,t,r,b=job["boxes"][-1]
    old=prior[t:b,l:r]
    fields=np.zeros((2,3,*old.shape),np.float32)
    for a,((x,y,u,v),maps) in enumerate(zip(job["boxes"],m,strict=True)):
        for i,z in enumerate(maps):
            fields[a,i,y-t:v-t,x-l:u-l]=cv2.resize(z,(u-x,v-y))
    binary=fields>=.5
    overlap=np.asarray([[iou(a,old) for a in pair] for pair in binary])
    support=overlap.mean(0)
    pairs=[iou(a,b) for a,b in zip(*binary,strict=True)]
    weights=(overlap+.15)**1.4*np.array([.40,.35,.25])
    # Preserve the original float64 weighted sum order without a 6-plane float64 temporary.
    def average(arr,w):
        result=np.multiply(arr[0],w[0],dtype=np.float64)
        for z,weight in zip(arr[1:],w[1:],strict=True):
            result+=np.multiply(z,weight,dtype=np.float64)
        return result/w.sum()
    view=[average(v,np.array([.4,.35,.25])) for v in fields]
    blend=average(fields.reshape(6,*old.shape),weights.flatten()).astype("float32")
    refined=connected(blend>=.5,old)
    alt=connected(blend>=.40,old)
    tight=connected(blend>=.58,old)
    prob=np.asarray(job["prob"])
    local=c.mean((0,1))
    plus=.35*prob+.65*local
    lab=int(plus.argmax())
    votes=(c.argmax(2)==lab).mean()
    agree=iou(view[0]>=.5,view[1]>=.5)
    feat=job["feat"]+[q.mean(),q.min(),q.max(),*support,*pairs,agree,iou(refined,old),
            overlap.std(),blend[old].mean(),blend[old].std(),blend.max(),iou(tight,alt),
            np.log((refined.sum()+1)/(old.sum()+1)),votes,prob[lab],local[lab],plus[lab],plus[lab]-np.sort(plus)[-2],
            c[:,:,lab].std(),*c[:,:,lab].mean(0),np.mean(c.max(2)),np.mean(support)*agree]
    desc=dict(seed=job["label"],lab=lab,local=int(local.argmax()),feat=list(map(float,feat)),
              quality=float(q.mean()),support=float(support.mean()),pair=float(agree),
              conf=float(plus[lab]),votes=float(votes),src=job["src"])
    def put(mask):
        if iou(mask,old)<.18:return prior
        out=np.zeros_like(prior)
        out[t:b,l:r]=mask
        return out
    smooth=cv2.GaussianBlur(old.astype("float32"),(0,0),float(np.clip(.04*np.sqrt(old.sum()),.8,6)))
    joint=connected(.74*blend+.26*smooth>=.5,old)
    return desc,put(joint),put(alt)

def soft(a,b):
    x,y,w,h=cv2.boundingRect((a|b).astype("uint8"))
    sl=np.s_[y:y+h,x:x+w]
    def sdf(mask):
        z=np.pad(mask[sl].astype("uint8"),1)
        return (cv2.distanceTransform(z,cv2.DIST_L2,5)-cv2.distanceTransform(1-z,cv2.DIST_L2,5))[1:-1,1:-1]
    result=np.zeros_like(a)
    result[sl]=sdf(a)*.45+sdf(b)*.55>=0
    return result if result.any() else a

def predict(items,margin,shape,jobs,models,counts,pairs):
    if not items and margin<1.5:return []
    data=[]
    for job,m,c,q in jobs:
        desc,joint,broad=region(job,m,c,q,shape)
        desc["score"]=float(np.mean([score(model,desc["feat"]) for model in models]))
        data.append((desc,joint,broad))
    def added(j):
        d,_,b=data[j]
        return dict(label=d["lab"],png=encode(b))
    if not items:
        if not data or margin<1.5:return []
        j=max(range(len(data)),key=lambda i:data[i][0]["score"])
        return ([added(j)] if data[j][0]["score"]>=.1 else [])

    old=[decode(v["png"],shape) for v in items]
    order=[]
    for j,(d,joint,broad) in enumerate(data):
        for i,v in enumerate(old):
            overlap=iou(v,joint)
            if overlap>=.15:order.append((overlap+.15*d["score"],i,j,overlap))
    matched={}
    used=set()
    conf=[.5]*len(items)
    start=list(items)
    for _,i,j,z in sorted(order,reverse=True):
        if i in matched or j in used:continue
        matched[i]=j
        used.add(j)
        d,_,b=data[j]
        conf[i]=d["score"]
        accept=.35<z<.8 and d["score"]>=.6 and d["pair"]>.55
        if accept:
            mask=soft(old[i],b)
            start[i]=dict(label=items[i]["label"],png=encode(mask))
    out=[]
    top=int(np.argmax(conf))
    labels=[v["label"] for v in items]
    for i,v in enumerate(start):
        common=any(pairs.get((b,v["label"]),0) for j,b in enumerate(labels) if j!=i)
        if v["label"]!=labels[top] and not common and conf[i]<.4 and data[matched[i]][0]["feat"][2]>np.log(.0015):
            continue
        out.append(v)
    choices=[]
    for j,(d,_,b) in enumerate(data):
        a=d["lab"]
        if a not in labels or d["seed"]!=a or d["score"]<=.35:continue
        prior=max((pairs.get((x,a),0)+.25)/(counts.get(x,0)+1) for x in labels)
        if prior>.2:choices.append((d["score"]+.25*prior,j))
    for _,j in sorted(choices,key=lambda z:-z[0]):
        if isolated(data[j][2],old):
            out.append(added(j))
            break
    return out




class ReviewStage:
    def __init__(self,root,fold,middle):
        self.middle = middle
        config = json.loads((Path(root)/"review.json").read_bytes())[str(fold)]
        self.models = config["models"]
        self.counts = {int(k):v for k,v in config["counts"].items()}
        self.pairs = {(a,b):v for a,b,v in config["pairs"]}

    def experts(self,pixels,hints):
        scene = self.middle.scene
        z,_ = scene._encode(pixels)
        z = whiten(z).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
        rgb = F.avg_pool2d(pixels.to(DEVICE),4)
        h = F.avg_pool2d(hints[:,None].to(DEVICE),5,1,2)
        with autocast_context():
            m,d,c,_ = scene.local.heads["context"](z,rgb,h)
            u,s,b,q = scene.local.heads["contour"](z,rgb,h)
            a,g = self.middle.views.heads["main"](z)
        w = F.avg_pool2d(h,4)
        def cls(t):
            return ((t*w).sum((2,3))/w.sum((2,3)).clamp_min(.0001)).softmax(1)
        mix = .65*m+.35*(.5+1.6*d).clamp(0,1)
        alt = .65*u+.35*(.5+1.6*s).clamp(0,1)
        masks = torch.cat([mix,alt,a[:,None].sigmoid()],1)
        classes = torch.stack([cls(c),cls(b),cls(g)],1)
        return masks.half().float().cpu().numpy(),classes.cpu().numpy(),q.sigmoid().cpu().numpy()

    @torch.inference_mode()
    def predict(self,images,items,margins,tiles,codes):
        if not len(images)==len(items)==len(margins)==len(tiles)==len(codes):
            raise ValueError("Mismatched stage inputs")
        live = [i for i,v in enumerate(items) if v or margins[i]>=1.5]
        pools = [[] for _ in images]
        jobs = []
        for offset in range(0,len(live),4):
            keys = live[offset:offset+4]
            x = codes[keys].to(FAST_DTYPE)/18
            with autocast_context():
                m,c = self.middle.scene.net(x.contiguous(memory_format=torch.channels_last))
            maps = m.sigmoid().cpu().numpy()
            scores = c.softmax(1).cpu().numpy()
            for j,i in enumerate(keys):
                shape = images[i].size[::-1]
                pools[i] = extract(shape,maps[j],scores[j],tiles[i])
                for p in pools[i]:
                    p["boxes"] = [box(p["png"],shape,s) for s in (2.25,3.75)]
                    jobs.append((i,p))

        decoded = [[] for _ in images]
        for start in range(0,len(jobs),4):
            chunk = jobs[start:start+4]
            pairs = []
            for i,p in chunk:
                prior = decode(p["png"],images[i].size[::-1])
                pairs.extend(roi(images[i],prior,r,self.middle.scene.local.transform) for r in p["boxes"])
            pixels,hints = (torch.stack(seq) for seq in zip(*pairs,strict=True))
            m,c,q = self.experts(pixels,hints)
            for j,(i,p) in enumerate(chunk):
                sl = slice(j*2,j*2+2)
                decoded[i].append((p,m[sl],c[sl],q[sl]))

        output = []
        for i,image in enumerate(images):
            rows = [v.record() for v in items[i]]
            selected = predict(rows,margins[i],image.size[::-1],decoded[i],self.models,self.counts,self.pairs)
            output.append([Candidate.read(v) for v in selected])
        return output,pools
