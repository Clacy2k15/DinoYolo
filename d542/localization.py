"""Native-mask consensus and three-branch single-image localization."""
import base64
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F
from .scene import SceneHead

def compress(mask):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    ok,buf=cv2.imencode(".png",mask[y:y+h,x:x+w].astype(np.uint8))
    if not ok or not w*h: raise ValueError("Invalid output mask")
    return [x,y,x+w,y+h,base64.b64encode(buf).decode("ascii")]


# Native cropped mask geometry from D411 and candidate features from D440.
def region(v):
    x,y,u,b,s=v["png"]
    mask=cv2.imdecode(np.frombuffer(base64.b64decode(s,validate=True),np.uint8),cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape!=(b-y,u-x) or mask.max()!=1: raise ValueError("PNG")
    return x,y,u,b,mask,int(mask.sum())

def overlap(a,b):
    x,y,u,v,m,i=a
    l,t,r,w,n,j=b
    p,q=max(x,l),max(y,t)
    h,k=min(u,r),min(v,w)
    if h<=p or k<=q: return 0.,0.,0.
    z=int((m[q-y:k-y,p-x:h-x]&n[q-t:k-t,p-l:h-l]).sum())
    return z/(i+j-z),z/i,z/j


def proposal(old,peers,c,info,bank):
    eligible=[]
    for v in bank:
        if v["label"]!=c: continue
        iou,a,b=overlap(old,v["region"])
        if iou<.20 and max(a,b)<.50: continue
        if any(overlap(p,v["region"])[0]>iou for p in peers): continue
        eligible.append((iou,v,a,b))
    if not eligible: return None
    iou,v,a,b=max(eligible,key=lambda item:item[0])
    x,y,u,d,_,area=old
    q=v["x"]
    logratio=np.log(a/b)
    confidence=q[3]-.5
    evidence=q[9]-info["posterior"][c]
    disagreement=1-iou
    features=[iou,a,b,logratio,abs(logratio),np.log(area),area/((u-x)*(d-y)),
              q[1],q[2],confidence,q[4],q[5],q[6],q[7],q[8],q[9],q[10],evidence,
              disagreement*confidence,logratio*confidence,disagreement*q[9],disagreement*evidence]
    return v,features


def fusion(original,regions):
    full=[original]+regions
    x,y,u,v=min(a[0] for a in full),min(a[1] for a in full),max(a[2] for a in full),max(a[3] for a in full)
    votes=np.zeros((v-y,u-x),np.uint8)
    def place(dst,reg):
        l,t,r,b,mask,_=reg
        dst[t-y:b-y,l-x:r-x]+=mask
    for reg in regions: place(votes,reg)
    out=np.zeros_like(votes)
    place(out,original)
    out[votes>=3]=1
    out[len(regions)-votes>=3]=0
    if not out.any(): return None
    l,t,r,b,m=compress(out.astype(bool))
    return [l+x,t+y,r+x,b+y,m]


def majority(masks):
    if masks[0]==masks[1] or masks[0]==masks[2]: return masks[0]
    if masks[1]==masks[2]: return masks[1]
    regs=[region(dict(png=p)) for p in masks]
    x,y,u,v=min(z[0] for z in regs),min(z[1] for z in regs),max(z[2] for z in regs),max(z[3] for z in regs)
    votes=np.zeros((v-y,u-x),np.uint8)
    for l,t,r,b,m,_ in regs: votes[t-y:b-y,l-x:r-x]+=m
    if votes.max()<2: return None
    l,t,r,b,p=compress(votes>=2)
    return [l+x,t+y,r+x,b+y,p]


def apply_changes(items,changes):
    old=[region(b) for b in items]
    accepted=[]
    out={}
    for i,png in changes:
        if png is None: continue
        a=region(dict(png=png))
        if any(overlap(a,p)[0]>=.5 for p in old[:i]+old[i+1:]+accepted): continue
        accepted.append(a)
        out[i]=png
    return out

def steps(items,labels,models):
    """Equivalent D440 representative followed by D443 stability and local fusion only."""
    if not items: return {}
    if len(items)!=len(labels) or len(models["leave"])!=4: raise ValueError("Branch shape")
    old=[region(b) for b in items]
    proposals=[[] for _ in old]
    stable=np.zeros(len(items),int)
    for j in range(4):
        view=yield j
        bank=[dict(v,region=region(v)) for v in view["candidates"]]
        for i,(mask,c) in enumerate(zip(old,labels,strict=True)):
            pair=proposal(mask,old,c,view["existing"][i],bank)
            if pair is None: continue
            v,x=pair
            m=models["all"]
            gain=float(np.dot(m["w"],x)+m["bias"])
            if gain<=0: continue
            safe=all(np.dot(x,m["w"])+m["bias"]>0 for m in models["leave"])
            stable[i]+=int(safe)
            proposals[i].append((v["region"],gain,safe))
        # A single unstable slot may still veto another slot through D440 overlap.
        # Exit only when the entire image is unable to reach three stable votes.
        if stable.max()+3-j<3: return {}
    changes=[]
    prior=[]
    for i,choices in enumerate(proposals):
        reps=[]
        for a,gain,_ in choices:
            ious=[overlap(a,p)[0] for p,_,_ in choices]
            if sum(q>=.5 for q in ious)>=3: reps.append((sum(ious),gain,a,ious))
        if not reps: continue
        _,_,a,ious=max(reps,key=lambda z:z[:2])
        if any(overlap(a,p)[0]>=.5 for p in old[:i]+old[i+1:]+prior): continue
        prior.append(a)
        aligned=[v for v,q in zip(choices,ious,strict=True) if q>=.5]
        if sum(v[2] for v in aligned)>=3:
            changes.append((i,fusion(old[i],[v[0] for v in aligned])))
    return apply_changes(items,changes)



def weights(items,shape):
    """Area pooling for original masks only depends on the image and the ROI."""
    out=[]
    for item in items:
        l,t,r,b,m,_=region(item)
        a=np.zeros(shape,np.float32)
        a[t:b,l:r]=m
        out.append(cv2.resize(a,(70,70),interpolation=cv2.INTER_AREA))
    return out


def convert(mask,classes,shape,prior,allowed):
    # D341 components, discarding impossible classes before native resampling.
    m=mask.astype(np.float32)
    c=classes.astype(np.float32)
    def posterior(w):
        return (c*w[None]).sum((1,2))/max(1.e-8,w.sum())
    previous=[dict(posterior=posterior(w).tolist()) for w in prior]
    n,index,stats,_=cv2.connectedComponentsWithStats((m>=.5).astype("uint8"))
    new=[]
    for i in np.argsort(-stats[1:,4])[:12]+1:
        x,y,w,h,area=map(int,stats[i])
        if area<max(2,round(m.size*.00002)): continue
        part=index==i
        probs=posterior(cv2.resize(part.astype(np.float32),(70,70),interpolation=cv2.INTER_AREA))
        label=int(probs.argmax())
        if label not in allowed: continue
        rim=(cv2.dilate(part.astype("uint8"),np.ones((5,5),"uint8"))>0)&~part
        v=m[part]
        field=np.where(part|(rim&(m<.5)),m,0.)
        native=cv2.resize(field,shape[::-1])>=.5
        if not native.any(): continue
        features=[np.log(area/m.size),area/(w*h),abs(np.log(w/h)),v.mean(),v.max(),v.std(),
                  (v>=.75).mean(),m[rim].mean() if rim.any() else 0.,m.max()-v.max(),probs[label],
                  probs[label]-np.sort(probs)[-2],len(stats)-1]
        new.append(dict(png=compress(native),label=label,x=list(map(float,features))))
    return dict(existing=previous,candidates=new)


def combine(items,outputs):
    changes=[]
    for i,b in enumerate(items):
        p=majority([o.get(i,b["png"]) for o in outputs])
        if p and p!=b["png"]: changes.append((i,p))
    out=apply_changes(items,changes)
    return [out.get(i,b["png"]) for i,b in enumerate(items)]

class Fine(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=SceneHead()
        self.detail=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU(),
                    nn.Conv2d(16,16,3,padding=1),nn.GELU(),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def forward(self,z,rgb):
        m,c=self.body(z)
        local=rgb-F.avg_pool2d(rgb,9,1,4,count_include_pad=False)
        hint=m[:,None].sigmoid()
        feat=torch.cat([rgb,local,hint,F.avg_pool2d(hint,7,1,3)],1)
        return m+self.detail(feat)[:,0].float(),c

class Compact:
    def __init__(self, path, digest):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("File hash")
            f.seek(0)
            package = torch.load(f, map_location="cpu", weights_only=True)
        self.branches = tuple(package["branches"])
        if package["version"] != "D462" or self.branches not in (("R2","R3","S4"), ("R2","R3")):
            raise ValueError("Unknown package")
        self.config = package["config"]
        self.models = {}
        with torch.device("meta"):
            template = Fine()
        layout = {n: torch.bfloat16 if isinstance(m,torch.nn.Conv2d) else torch.float32
                  for k,m in template.named_modules() for n in
                  (k+"."+p for p,_ in m.named_parameters(recurse=False))}
        for name,state in package["heads"].items():
            if any(w.dtype != layout[k] for k,w in state.items()):
                raise ValueError("Weight dtype")
            with torch.device("meta"):
                net = Fine()
            net.load_state_dict(state, strict=True, assign=True)
            if FAST_DTYPE == torch.float32:
                net.float()
            self.models[name] = net.eval().requires_grad_(False).to(device=DEVICE,memory_format=torch.channels_last)
        if len(self.models) != 10*len(self.branches):
            raise ValueError("Head count")

class Single:
    """Single-caller engine backed by the full D462 Compact package."""
    def __init__(self, model):
        if model.branches != ("R2","R3","S4"):
            raise ValueError("Full three-branch package required")
        self.model = model
        self.pool = ThreadPoolExecutor(4)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.pool.shutdown(wait=True)

    @torch.inference_mode()
    def predict(self, items, labels, shape, folds, x, rgb):
        """One ROI list, original labels, (height,width), four fold IDs and CPU or CUDA B=1 inputs."""
        if len(items)!=len(labels): raise ValueError("Slot count")
        if not items: return [], 0
        if x.shape!=(1,2304,70,70) or x.dtype!=torch.int8: raise ValueError("Tokens")
        if rgb.shape!=(1,3,280,280) or rgb.dtype!=torch.float16: raise ValueError("RGB")
        if len(folds)!=4 or any(f not in range(1,6) for f in folds): raise ValueError("Fold IDs")
        prior = self.pool.submit(weights, items, shape)
        z = (x.to(DEVICE).to(FAST_DTYPE)/18).contiguous(memory_format=torch.channels_last)
        b = rgb.to(DEVICE).float()
        calls = 0

        def compute(name):
            nonlocal calls
            with autocast_context():
                m,c = self.model.models[name](z,b)
            # Transfer only after both output kernels have been enqueued.
            m,c = m.sigmoid().half(), c.softmax(1).half()
            calls += 1
            return self.pool.submit(convert,m[0].cpu().numpy(),c[0].cpu().numpy(),shape,prior.result(),labels)

        def run(which):
            pending = {}
            out = {}
            for i in which:
                cfg = self.model.config[f"{self.model.branches[i]}/F{folds[i+1]}"]
                gen = steps(items,labels,cfg["models"][str(folds[0])])
                if next(gen)!=0: raise RuntimeError("Start")
                ids = cfg["ids"]
                # Four views need three votes. Even zero yes votes after one cannot stop this branch.
                pending[i] = (ids,gen,[compute(ids[0]),compute(ids[1])])
            while pending:
                for i in list(pending):
                    ids,gen,queue = pending[i]
                    try:
                        for job in queue:
                            j = gen.send(job.result())
                        pending[i] = (ids,gen,[compute(ids[j])])
                    except StopIteration as end:
                        out[i] = end.value
                        del pending[i]
            return out

        results = run((0,1))
        third = {} if results[0]==results[1] else run((2,))[2]
        return combine(items,[results[0],results[1],third]), calls
