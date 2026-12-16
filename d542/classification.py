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


def packed(states):
    """Three seeds per feature width. Reuse the same 12 dropout draws for each ROI."""
    heads = [h for h,_ in states]
    def stack(key):
        return torch.stack([h[key] for h in heads])
    w = stack("trunk.1.weight")
    masks = []
    for state,rng in states:
        restore_rng(rng)
        x = w.new_ones(1,w.shape[2])
        z = w.new_ones(1,w.shape[1])
        draws = [(F.dropout(x,.25),F.dropout(z,.15)) for _ in range(12)]
        masks.append(tuple(torch.stack(ts) for ts in zip(*draws,strict=True)))
    return (w.transpose(1,2),stack("trunk.2.weight")[:,None],stack("trunk.2.bias")[:,None],
            F.normalize(stack("head.weight"),dim=-1).transpose(1,2),
            *(torch.stack(ts) for ts in zip(*masks,strict=True)))


def forward(pack,x,mc):
    w,scale,bias,out,inputs,latent = pack
    rows = len(x)
    if mc:
        x = (inputs*x).flatten(1,2)
    else:
        x = x.expand(len(w),-1,-1)
    z = F.layer_norm(torch.bmm(x,w),(128,))
    z = F.gelu(z*scale+bias)
    if mc:
        z = (z.view(len(w),12,rows,128)*latent).flatten(1,2)
    scores = (18*torch.bmm(F.normalize(z,dim=-1),out)).softmax(-1)
    return scores.view(len(w),-1,rows,69)


def predict_heads(heads,inputs,idx=None):
    values = []
    for pack,x in zip(heads,inputs,strict=True):
        if idx is not None:
            x = x.index_select(0,idx)
        values.append(forward(pack,x,idx is not None))
    # Interleave paired inputs in training order, keeping the seed sequence.
    return torch.stack(values,1).flatten(0,1).permute(2,0,1,3)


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
            with torch.random.fork_rng(devices=rng_devices()):
                self.views[n]=(q["preprocess"],(packed(states[::2]),packed(states[1::2])))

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
        p = np.empty((n,24,69),np.float32)
        offsets = np.zeros(n,int)
        slots = []
        raw = torch.cat([predict_heads(h,x) for h,x,_ in groups],0)[:,:,0].cpu().numpy()
        cursor = 0
        for _,_,ids in groups:
            slots.append(offsets[ids])
            p[ids[:,None],offsets[ids,None]+np.arange(6)] = raw[cursor:cursor+len(ids)]
            offsets[ids] += 6
            cursor += len(ids)
        if not np.all(offsets==24):
            raise ValueError("Missing held-out heads")
        avg = p.mean(1)
        top = avg.argmax(1)
        support = (p.argmax(2)==top[:,None]).sum(1)
        diff = avg[np.arange(n),top]-avg[np.arange(n),old]
        active = (top!=old)&(support>=18)&(diff>=.1)
        labels = old.copy()
        if not active.any():
            if return_probs:
                return labels,0,avg[np.arange(n),labels].astype(np.float32)
            return labels,0
        pos = np.cumsum(active)-1
        votes = np.empty((active.sum(),24,12,69),np.float32)
        indices,values = [],[]
        for (h,x,ids),start in zip(groups,slots,strict=True):
            loc = np.flatnonzero(active[ids])
            if len(loc):
                indices.append((pos[ids[loc]],start[loc]))
                values.append(predict_heads(h,x,torch.as_tensor(loc,device=x[0].device)))
        raw = torch.cat(values).cpu().numpy()
        cursor = 0
        for k,start in indices:
            votes[k[:,None],start[:,None]+np.arange(6)] = raw[cursor:cursor+len(k)]
            cursor += len(k)
        for i in np.flatnonzero(active):
            a = votes[pos[i]]
            if np.quantile(a[:,:,top[i]]-a[:,:,old[i]],.05)>0:
                labels[i] = top[i]
        if return_probs:
            return labels,int(active.sum()),avg[np.arange(n),labels].astype(np.float32)
        return labels,int(active.sum())
