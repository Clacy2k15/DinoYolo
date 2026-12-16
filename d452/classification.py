"""Three-seed classification and uncertainty checks for proposed replacements."""
import hashlib
import json
from pathlib import Path

import torch
from device import DEVICE, restore_rng, rng_devices
from torch.nn import functional as F
import numpy as np


def encode(params,x,g,context):
    mu,mean,std,center,scale,weight=[params[k].float().numpy() for k in ("mu","mean","std","center","scale","weight")]
    v=x-mu
    v/=np.linalg.norm(v,axis=2,keepdims=True).clip(min=1.e-6)
    v=(v*weight[None,:,None]).reshape(len(x),-1)
    a=np.clip((g-mean)/std,-3,3)*.12
    general=torch.from_numpy(np.concatenate([v,a],axis=1)).float().to(DEVICE)
    z=torch.from_numpy(((context-center)/scale).clip(-3,3)).float().to(DEVICE)
    cut=params["cut"]
    pairs=torch.cat([general,.30*F.normalize(z[:,:cut]),.30*F.normalize(z[:,cut:])],1)
    return general,pairs


def hidden(head,x):
    z=F.linear(x,head["trunk.1.weight"])
    return F.gelu(F.layer_norm(z,(128,),head["trunk.2.weight"],head["trunk.2.bias"]))


def output(head,z):
    return (18*F.linear(F.normalize(z),F.normalize(head["head.weight"]))).softmax(1)


def forward(head,x):
    return output(head,hidden(head,x))


def sample(head,x,rng,index=None):
    """Preserve full-batch dropout RNG positions even when skipping projection of resolved rows."""
    restore_rng(rng)
    if index is None:
        return torch.stack([output(head,F.dropout(hidden(head,F.dropout(x,.25)),.15)) for _ in range(12)])
    # Both masks are generated at original shape to preserve generator advancement.
    # Only the unresolved rows pass through the learned layers.
    ones=torch.ones_like(x)
    latent=x.new_ones((len(x),128))
    selected=x.index_select(0,index)
    a,b=[],[]
    for _ in range(12):
        a.append(F.dropout(ones,.25).index_select(0,index)*selected)
        b.append(F.dropout(latent,.15).index_select(0,index))
    logits=output(head,hidden(head,torch.cat(a))*torch.cat(b))
    return logits.view(12,len(index),69)


@torch.inference_mode()
def evaluate(groups,old,slots,compact=True,reference=None):
    """groups: [(per-head weights/RNG, pair of CUDA input matrices, global ROI indices)].
    Every slot is covered by four views. Keep D448 order for means and quantiles.
    """
    size=len(slots)
    nheads=len(groups[0][0])
    total=nheads*4
    threshold=3*total//4
    if total not in (16,24): raise ValueError("Expected two or three seeds")
    p=np.empty((size,total,69),np.float32)
    index=np.zeros(size,int)
    offsets=[]
    for heads,x,ids in groups:
        if len(heads)!=nheads or len(set(ids))!=len(ids): raise ValueError("Head or slot alignment")
        offsets.append(index[ids])
        for j,(state,rng) in enumerate(heads):
            p[ids,index[ids]+j]=forward(state,x[j%2]).cpu().numpy()
        index[ids]+=nheads
    if np.any(index!=total): raise ValueError("Missing held-out views")
    avg=p.mean(1)
    top=avg.argmax(1)
    support=(p.argmax(2)==top[:,None]).sum(1)
    diff=avg[np.arange(size),top]-avg[np.arange(size),old]
    need=(top!=old)&(support>=threshold)&(diff>=.1)
    active=need if compact else np.ones(size,bool)
    out=np.asarray(old).copy()
    pos=np.cumsum(active)-1
    mc=np.empty((active.sum(),total,12,69),np.float32)
    with torch.random.fork_rng(devices=rng_devices()):
        for i,((heads,x,ids),start) in enumerate(zip(groups,offsets,strict=True)):
            where=np.flatnonzero(active[ids])
            if not len(where): continue
            gpu_ids=torch.as_tensor(where,device=x[0].device) if compact else None
            for j,(state,rng) in enumerate(heads):
                values=sample(state,x[j%2],rng,gpu_ids).transpose(0,1).cpu().numpy()
                mc[pos[ids[where]],start[where]+j]=values
    if reference is not None:
        det,draws=reference
        err=[float(np.abs(p-det).max()),float(np.abs(mc-draws[active]).max(initial=0))]
    else: err=None
    for k in np.flatnonzero(need):
        a=mc[pos[k]]
        if np.quantile(a[:,:,top[k]]-a[:,:,old[k]],.10)>0:out[k]=top[k]
    return out,int(active.sum()),err,avg[np.arange(size),out].astype(np.float32)

MANIFEST="ad7eda565bca1c2a590b603b36d6889f83a127daca857552ba5a610aad6e82d7"

def verify(path,digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
            raise ValueError(f"Unexpected digest for {path}")


class R1Heads:
    """Use the complete three-seed classifier."""
    def __init__(self,root):
        variant = "three"
        root=Path(root)
        verify(root/"packages.json",MANIFEST)
        manifest=json.loads((root/"packages.json").read_bytes())
        self.views={}
        for n,entry in manifest["files"].items():
            path=root/variant/(n+".pt")
            verify(path,entry[variant])
            q=torch.load(path,weights_only=True,map_location="cpu")
            if q["tag"]!=manifest["tag"] or q["group"]!=n: raise ValueError("Package identity")
            states=[({k:v.float().to(DEVICE) for k,v in head.items()},rng) for head,rng in q["heads"]]
            self.views[n]=(q["preprocess"],states)

    @torch.inference_mode()
    def predict(self,old,folds,x,geo,context,*,return_probs=False):
        """Return new labels and count of uncertain instances. Preserve input order within every view."""
        old=np.asarray(old)
        folds=np.asarray(folds)
        n=len(old)
        if old.shape!=(n,) or folds.shape!=(n,) or not all(len(a)==n for a in (x,geo,context)):
            raise ValueError("Mismatched ROI arrays")
        if not n:
            return (np.empty(0,dtype=int),0,np.empty(0,dtype=np.float32)) if return_probs else (np.empty(0,dtype=int),0)
        if not np.isin(folds,[1,2,3,4,5]).all() or not np.isin(old,np.arange(69)).all():
            raise ValueError("Unknown R1 fold or class")
        if not all(a.dtype==np.float32 and np.isfinite(a).all() for a in (x,geo,context)):
            raise ValueError("Expected finite float32 descriptors")
        groups=[]
        for name,(params,states) in self.views.items():
            ids=np.flatnonzero(np.isin(folds,[int(name[1]),int(name[2])]))
            if ids.size:
                inputs=encode(params,x[ids],geo[ids],context[ids])
                groups.append((states,inputs,ids))
        labels,uncertain,_,conf=evaluate(groups,old.astype(int),range(n),compact=True)
        if return_probs:
            return labels,uncertain,conf
        return labels,uncertain
