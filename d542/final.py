"""Final mask and class predictions from an image and ordered segmentation candidates."""
import math
import json
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import torch
from device import DEVICE, autocast_context
from torch.nn import functional as F
from torchvision import transforms
from dinoyolo_candidates.geometry import decode as restore
from .classification import R1Heads
from .localization import Compact, Single, region

def check(ok, message):
    if not ok:
        raise ValueError(message)

SIZE=128

def stats(x):
    if x.size==0: return [0.]*4
    return [x.mean(),x.std(),*np.percentile(x,[10,90])]

def edge(a):
    dx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3)/8
    dy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)/8
    return dx,dy,cv2.magnitude(dx,dy)

def continuity(grad,m):
    # Along each scanline crossing the ROI, compare texture at the two ends
    # to the strongest edge and mean energy between them.
    ok=m.any(1)
    i=np.flatnonzero(ok)
    l=np.argmax(m[ok],1)
    r=m.shape[1]-1-np.argmax(m[ok,::-1],1)
    off=np.arange(1,8)
    a=grad[i[:,None],np.maximum(l[:,None]-off,0)].max(1)
    b=grad[i[:,None],np.minimum(r[:,None]+off,m.shape[1]-1)].max(1)
    w=np.minimum(a,b)
    peak=(grad*m).max(1)[ok]
    mid=(grad*m).sum(1)[ok]/m[ok].sum(1)
    return [*stats(w),*stats(abs(a-b)),*stats(peak-w),*stats(mid-w),
            (w*(w-peak)).sum()/(w.sum()+1.e-5),np.mean(peak<.5*w)]

def neighborhood(lab,gray,grad,m,valid,ring):
    # Strided translations cover a full mask width at this normalized scale.
    # Exclude the source, padded pixels and poorly supported shifts.
    yy,xx=np.where(ring|m)
    z=m[yy,xx]
    grey=gray[yy,xx]
    strength=grad[yy,xx]
    candidates=[]
    for dy in range(-36,37,12):
        for dx in range(-36,37,12):
            if dx==dy==0: continue
            y,x=yy+dy,xx+dx
            legal=(y>=0)&(y<SIZE)&(x>=0)&(x<SIZE)
            y,x=y.clip(0,SIZE-1),x.clip(0,SIZE-1)
            ok=legal&valid[y,x]&~m[y,x]
            interior=ok&z
            outer=ok&~z
            if interior.sum()<.70*z.sum() or outer.sum()<.5*(~z).sum() or not outer.any(): continue
            residual=np.abs(gray[y,x]-grey)
            energy=np.abs(grad[y,x]-strength)
            distance=(residual[outer]+2*energy[outer]).mean()
            candidates.append((distance,dy,dx,interior,outer,residual,energy,y,x))
    features=[len(candidates)]
    vectors=[]
    for cost,dy,dx,inside,outside,d,e,y,x in sorted(candidates,key=lambda v:v[0])[:3]:
        vals=[cost,*stats(d[inside]),*stats(e[inside]),d[inside].mean()-d[outside].mean(),
              e[inside].mean()-e[outside].mean(),(strength[inside]-grad[y[inside],x[inside]]).mean()]
        diff=lab[yy[inside],xx[inside]]-lab[y[inside],x[inside]]
        vals.extend(diff.mean(0))
        vals.extend(np.abs(diff).mean(0))
        vectors.append(vals)
    v=np.asarray(vectors or [[0.]*18])
    features.extend(v.mean(0))
    features.extend(v.std(0))
    for ch in (*cv2.split(lab),grad,gray-cv2.GaussianBlur(gray,(0,0),3)):
        a,b=np.array(stats(ch[m])),np.array(stats(ch[ring]))
        features.extend([*b,*(a-b)])
    return features

def describe(rgb,png):
    x,y,u,v,_=png
    size=max(32,int(np.ceil(2.8*max(u-x,v-y))))
    l,t=(x+u-size)//2,(y+v-size)//2
    scale=SIZE/size
    mat=np.array([[scale,0,-l*scale],[0,scale,-t*scale]],np.float32)
    def warp(a,how): return cv2.warpAffine(a,mat,(SIZE,SIZE),flags=how)
    valid=warp(np.ones(rgb.shape[:2],np.uint8),0)>0
    patch=cv2.warpAffine(rgb,mat,(SIZE,SIZE),borderMode=cv2.BORDER_REFLECT101)
    mask=restore(png,rgb.shape[:2])
    m=(warp(mask.astype(np.uint8),0)>0)&valid
    if not m.any():
        yy,xx=np.where(mask)
        m[np.clip(np.rint((yy-t)*scale).astype(int),0,127),np.clip(np.rint((xx-l)*scale).astype(int),0,127)]=True
    mm=m.astype("uint8")
    def grow(n): return cv2.dilate(mm,np.ones((n,n),np.uint8))>0
    band=grow(5)&~(cv2.erode(mm,np.ones((5,5),np.uint8))>0)&valid
    ring=grow(19)&~grow(5)&valid
    lab=cv2.cvtColor(patch.astype("float32")/255,cv2.COLOR_RGB2Lab)
    gray=lab[:,:,0].copy()/100
    contour,h=cv2.findContours(mm,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    area=m.sum()
    boundary=sum(cv2.arcLength(c,True) for c in contour)
    hull=cv2.contourArea(cv2.convexHull(np.concatenate(contour)))
    shape=[np.log(size),np.log((u-x)/(v-y)),area/(hull+1),boundary/np.sqrt(area),
           area/((u-x)*(v-y)*scale**2),len(contour),sum(h[0,:,3]>=0),
           *np.log1p(1.e4*np.abs(cv2.HuMoments(cv2.moments(mm)).ravel()))]
    for sigma in (1.,3.):
        dx,dy,g=edge(cv2.GaussianBlur(gray,(0,0),sigma))
        for region in (m,band):
            a,b=dx[region],dy[region]
            bins=np.histogram(np.arctan2(b,a)%np.pi,bins=8,range=(0,np.pi),weights=g[region])[0]
            shape.extend([*stats(g[region]),*(bins/(bins.sum()+1.e-6))])
        shape.extend(continuity(g,m))
        shape.extend(continuity(g.T,m.T))
        if sigma==1.: near=neighborhood(lab,gray,g,m,valid,ring)
    arr=np.array(shape+near,dtype=np.float32)
    check(np.isfinite(arr).all(),"Features")
    return arr,len(shape)

def box(png,shape):
    h,w=shape
    x,y,u,v=png[:4]
    length=max(128,round(2**(math.ceil(2*math.log2(3*max(u-x,v-y)))/2)))
    t=round(length/6)
    l=max(0,min(w-length,round((x+u)/2/t)*t-length//2))
    a=max(0,min(h-length,round((y+v)/2/t)*t-length//2))
    r,b=min(w,l+length),min(h,a+length)
    check(l<=x<u<=r and a<=y<v<=b,"ROI bounds")
    return l,a,r,b

def project(fc,x,rows):
    flat=x.reshape(-1,x.size(-1))
    if len(flat)!=4905:return fc(x)
    y=fc(F.pad(flat,(0,0,0,rows-len(flat))))
    return y[:len(flat)].view(*x.shape[:-1],-1)

class Adjust(torch.nn.Module):
    def __init__(self,fc,rows):
        super().__init__()
        self.fc,self.rows=fc,rows
    def forward(self,x):
        return project(self.fc,x,self.rows)

def adjust(enc,rows):
    for b in enc.blocks:
        fc=b.mlp.fc2
        if isinstance(fc,Adjust):fc=fc.fc
        b.mlp.fc2=Adjust(fc,rows) if rows else fc

DIGEST="6c6d7ad82c39b4042a7705e9c24c7e64e299793a2062399918f884054aff71ee"

class FinalModels:
    def __init__(self, encoder, directory):
        self.encoder = encoder
        adjust(encoder, 5376)
        root = Path(directory)
        config = json.loads((root/"gate.json").read_bytes())["config"]
        def transform(size):
            return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                transforms.Normalize(config["normalize_mean"], config["normalize_std"])])
        self.full = transform(1120)
        self.crop = transform(560)
        self.classifier = R1Heads(root/"classification")
        self.locator = Single(Compact(root/"localization.pt", DIGEST))

    def close(self):
        self.locator.close()

    def layers(self,x):
        with autocast_context():
            return self.encoder._get_intermediate_layers_not_chunked(x.to(DEVICE),[3,7,11])

    def dense(self,pil):
        x=self.full(pil)[None]
        layers=self.layers(x)
        z=torch.stack([F.layer_norm(t[:,5:].float(),(768,)) for t in layers],1)
        z=z.transpose(2,3).reshape(1,2304,70,70).clamp(-3,3)
        y=z-z.mean((2,3),keepdim=True)
        y=y*(y.square().mean((2,3),keepdim=True)+.0025).rsqrt()
        z=(y.clamp(-5,5)+.65*z).half()
        return (18*z).round().clamp(-127,127).to(torch.int8),F.avg_pool2d(x,4).half()

    def descriptors(self,rgb,pil,items):
        h,w=rgb.shape[:2]
        images={}
        ids,weights,geo,edges=[],[],[],[]
        for item in items:
            png=item["png"]
            bounds=box(png,(h,w))
            l,t,r,b=bounds
            if bounds not in images:images[bounds]=(len(images),self.crop(pil.crop(bounds)))
            ids.append(images[bounds][0])
            x,y,u,v,mask,area=region(item)
            patch=np.zeros((b-t,r-l),np.float32)
            patch[y-t:v-t,x-l:u-l]=mask
            a=cv2.resize(patch,(35,35),interpolation=cv2.INTER_AREA)
            ring=np.maximum(cv2.dilate(a,np.ones((7,7),np.uint8))-a,0)
            if ring.sum()<1e-5:ring=np.ones_like(a)
            weights.append(np.stack([a/a.sum(),ring/ring.sum()]))
            geo.append([(x+u)*.5/w,(y+v)*.5/h,np.log(area/(h*w)),np.log((u-x)/(v-y)),area/((u-x)*(v-y))])
        layers=self.layers(torch.stack([q[1] for q in images.values()]))
        weights=torch.from_numpy(np.stack(weights)).to(DEVICE).flatten(2)
        idx=torch.as_tensor(ids,device=DEVICE)
        desc=[]
        for z in layers:
            tokens=F.layer_norm(z[:,5:].float(),(768,))
            pooled=torch.bmm(weights,tokens[idx])
            desc.extend([pooled[:,0],pooled[:,0]-pooled[:,1],F.layer_norm(z[idx,0].float(),(768,))])
        features=torch.stack(desc,1).half()
        for item in items: edges.append(describe(rgb,item["png"])[0])
        return features.float().cpu().numpy(),np.asarray(geo,np.float32),np.stack(edges)

    @torch.inference_mode()
    def extract(self,rgb,items,folds):
        if not items:raise ValueError("Expected at least one D272 candidate")
        pil=Image.fromarray(rgb)
        labels=[v["label"] for v in items]
        x,b=self.dense(pil)
        masks,calls=self.locator.predict(items,labels,rgb.shape[:2],folds,x,b)
        # D450 classifies the original ROIs, never the replacements.
        descriptors=self.descriptors(rgb,pil,items)
        return masks,calls,descriptors

    @torch.inference_mode()
    def predict(self,rgb,items,folds):
        if not items:return []
        masks,_,descriptors=self.extract(rgb,items,folds)
        labels,_=self.classifier.predict([v["label"] for v in items],[folds[0]]*len(items),*descriptors)
        return [dict(label=int(label),png=png) for label,png in zip(labels,masks,strict=True)]
