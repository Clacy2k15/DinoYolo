"""Recover native-resolution anchors with the shared global and two-scale local heads."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from device import DEVICE
from torch.nn import functional as F
from dinoyolo_candidates import Candidate, decode, encode
from dinoyolo_candidates.geometry import box, connected, isolated, iou
from .teacher_views import score
from .teacher_tail import posterior
from .gate import verified
from .zoom_search import windows, append_zoom

CUTS=(.30,.50,.70,.85)
SIZE=224

def propose(p,classes,shape):
    h,w=shape
    field=cv2.resize(p,(SIZE,SIZE))
    best=float(field.max())
    pool=[]
    for t in CUTS:
        if best<t: continue
        n,components,stats,_=cv2.connectedComponentsWithStats((field>=t).astype("uint8"))
        records=[]
        for i in np.argsort(-stats[1:,4])[:12]+1:
            x,y,u,v,a=map(int,stats[i])
            if a<5 or a>.55*field.size: continue
            m=components==i
            z=field[m]
            peak=float(z.max())
            records.append((peak+.025*np.log(a),i,m,z,x,y,u,v,a))
        for _,i,m,z,x,y,u,v,a in sorted(records,reverse=True)[:3]:
            prior=[np.count_nonzero(m&r["region"])/np.count_nonzero(m|r["region"]) for r in pool]
            if max(prior,default=0)>.96: continue
            weights=(field*m).reshape(28,8,28,8).sum((1,3))
            prob=classes.reshape(69,-1)@(weights/weights.sum()).ravel()
            label=int(prob.argmax())
            second,top=np.sort(prob)[-2:]
            rim=(cv2.dilate(m.astype("uint8"),np.ones((9,9),"uint8"))>0)&~m
            diff=z.mean()-field[rim].mean()
            mask=cv2.resize(m.astype("float32"),(w,h))>=.5
            score=float(z.max()*top)
            features=[t,z.mean(),z.max(),z.std(),diff,best-z.max(),np.log(a/field.size),a/(u*v),
                      abs(np.log(u/v)),float(x==0 or y==0 or x+u==SIZE or y+v==SIZE),
                      top,top-second,-(prob*np.log(prob+1.e-8)).sum(),score]
            pool.append(dict(x=list(map(float,features)),score=score,label=label,region=m,mask=mask))
    for c in pool:
        close=[np.count_nonzero(c["region"]&r["region"])/np.count_nonzero(c["region"]|r["region"])
               for r in pool if c is not r]
        c["x"].extend([max(close,default=0),sum(close)/3])
    return pool

def descriptor(x,weights):
    # Paired foreground, context and local contrast from two frozen feature layers.
    x=x.float().clamp(-3,3).flatten(2)
    w=F.interpolate(weights.float()[:,None],(28,28),mode="area").flatten(2)
    fg=(x*w).sum(2)/w.sum(2).clamp_min(.0001)
    mean=x.mean(2)
    parts=[F.normalize(v,dim=1)*s for z,s in [(fg,1.),(fg-mean,1.),(mean,.45)] for v in z.chunk(2,dim=1)]
    return F.normalize(torch.cat(parts,1),dim=1)


def kernel(a,b):
    sim=(a@b.T).clamp(-1,1)
    return .5*sim+.35*sim.square()+.15*sim.pow(4)


def infer(model,x):
    k=kernel(x,model["train"])
    return k@model["alpha"]

def scan(p,occupied):
    h,w=occupied.shape
    heat=cv2.resize(p,(224,224))
    busy=cv2.resize(occupied.astype("float32"),(224,224),interpolation=cv2.INTER_AREA)
    heat[cv2.dilate(busy,np.ones((9,9),"uint8"))>.04]=0
    found=[]
    for n in range(2):
        y,x=map(int,np.unravel_index(heat.argmax(),heat.shape))
        peak=float(heat[y,x])
        if peak<(.14 if n or occupied.any() else .025): break
        binary=(heat>=peak*.46).astype("uint8")
        _,region,_,(l,t,u,v)=cv2.floodFill(binary,None,(x,y),2,flags=8)
        cx=(.5*(x+.5)+.5*(l+.5*u))*w/224
        cy=(.5*(y+.5)+.5*(t+.5*v))*h/224
        size=min(.42*min(w,h),max(u*w/224,v*h/224,.046*min(h,w)))
        rect=(cx-size/2,cy-size/2,cx+size/2,cy+size/2)
        views=[box(rect,(h,w),s) for s in (2.15,4.10)]
        found.append(dict(peak=peak,x=(x+.5)*w/224,y=(y+.5)*h/224,coords=views))
        heat[cv2.dilate((region==2).astype("uint8"),np.ones((13,13),"uint8"))>0]=0
        cv2.circle(heat,(x,y),15,0.,-1)
    return found

def proposals(job,views,field,shape,occupied,table):
    (x,y,r,b),(l,t,u,v)=job["coords"]
    a=views[0]
    d=views[1]
    small=np.zeros((v-t,u-l),np.float32)
    small[y-t:b-t,x-l:r-l]=cv2.resize(a[0],(r-x,b-y))
    large=cv2.resize(d[0],(u-l,v-t))
    g=cv2.resize(field[0],shape[::-1])[t:v,l:u]
    avg=.42*small+.42*large+.16*g
    center=(job["x"]-l,job["y"]-t)
    local_base=[m[t:v,l:u] for m in occupied]
    output=[]
    for cut in (.40,.58):
        _,cc,stats,centroids=cv2.connectedComponentsWithStats((avg>=cut).astype("uint8"))
        ranking=[]
        for j,(x0,y0,w0,h0,area) in enumerate(stats[1:],1):
            if area<9: continue
            dist=np.linalg.norm(centroids[j]-center)/(r-x)
            if dist>.55: continue
            m=cc==j
            if any(np.count_nonzero(m&base)>.42*area for base in local_base): continue
            ranking.append((float(avg[m].max()+.04*np.log(area)-dist),j,dist))
        if not ranking: continue
        _,j,dist=max(ranking)
        m=cc==j
        mask=np.zeros(shape,bool)
        mask[t:v,l:u]=m
        if not isolated(mask,occupied): continue
        if any(iou(m,o["local"])>.94 for o in output): continue
        p=posterior(a[1],mask[y:b,x:r])
        q=posterior(d[1],m)
        z=posterior(field[1],mask)
        ridge=.5*(a[2]+d[2])
        lr=np.maximum(0,ridge)
        prob=.275*(p+q)+.30*z+.15*lr
        label=int(table[np.argmax(prob[table])])
        area=np.count_nonzero(m)
        _,_,bw,bh,_=stats[j]
        sa=small>=.50
        sb=large>=.50
        # Agreement at this component, ignoring disjoint secondary objects.
        ring=cv2.dilate(m.astype("uint8"),np.ones((11,11),"uint8"))>0
        support=iou(sa&ring,sb&ring)
        agreement=sum(int(vv.argmax()==label) for vv in (p,q,z,ridge))
        feat=[float(not occupied),job["peak"],g[m].mean(),small[m].mean(),large[m].mean(),
              avg[m].max(),dist,support,np.log(area/mask.size),area/(bw*bh),abs(np.log(bw/bh)),
              cut,prob[label],z[label],ridge[label],agreement]
        output.append(dict(local=m,x=list(map(float,feat)),label=label,png=encode(mask),score=float(prob[label])))
    return output

def residual(c):
    x=c["x"]
    return [x[2],.5*(x[3]+x[4]),x[7],x[8],x[9],x[10],x[12],x[13],x[14],x[15],0.]

def semantic(mask, label, bounds, scores, i, field):
    p,classes = field
    x,y,u,v = bounds[:4]
    area = np.count_nonzero(mask)
    basic = [scores[i],np.log(area/mask.size),area/((u-x)*(v-y)),abs(np.log((u-x)/(v-y))),
             len(scores),max(scores)-scores[i]]
    w = cv2.resize(mask.astype("float32"),(56,56),interpolation=cv2.INTER_AREA)
    r = cv2.resize(w,(28,28),interpolation=cv2.INTER_AREA)
    prob = classes.reshape(69,-1)@(r/r.sum()).ravel()
    return basic+[(p*w).sum()/w.sum(),p[w>0].max(),(p*w).sum()/max(.001,p.sum()),prob[label],
                  prob.max(),prob.max()-prob[label]]


def repair(original,label,rects,views,field,threshold):
    l,t,u,v = rects[-1]
    prior = original[t:v,l:u]
    classes,local = [],[]
    for (x,y,r,b),(m,c,_) in zip(rects,views,strict=True):
        classes.append(posterior(c,original[y:b,x:r]))
        a = np.zeros(prior.shape,np.float32)
        a[y-t:b-t,x-l:r-l] = cv2.resize(m,(r-x,b-y))
        local.append(a)
    mean = .5*(local[0]+local[1])
    gp = posterior(field[1],original)
    lp = .5*(classes[0]+classes[1])
    winner = int(lp.argmax())
    agree = classes[0].argmax()==classes[1].argmax()
    same = agree and classes[0].argmax()==winner and winner==gp.argmax()
    new = winner if same and min(lp[winner],gp[winner])>threshold else label
    stable = iou(local[0]>=.50,local[1]>=.50)
    out = original
    if stable>=.25 and prior.sum()==original.sum():
        sigma = float(np.clip(.035*np.sqrt(np.count_nonzero(prior)),.8,6.))
        smooth = cv2.GaussianBlur(prior.astype("float32"),(0,0),sigma)
        g = cv2.resize(field[0],original.shape[::-1])[t:v,l:u]
        revised = connected(.36*smooth+.49*mean+.15*g>=.5,prior)
        if iou(revised,prior)>=.35:
            out = np.zeros_like(original)
            out[t:v,l:u] = revised
    return out,new,(mean[prior].mean(),stable,lp[new],winner,agree)


class Anchors:
    def __init__(self,root,fold,views):
        self.views = views
        self.cfg = json.loads((Path(root)/"anchors.json").read_bytes())[str(fold)]
        state = verified(root,f"ridge{fold}.pt",self.cfg["digest"])
        self.ridge = {k:v.float().to(DEVICE) for k,v in state.items()}

    def crop(self,image,rects,*,residual_scan=False):
        distinct = list(dict.fromkeys(rects))
        result = {}
        for i in range(0,len(distinct),8):
            keys = distinct[i:i+8]
            x = torch.stack([self.views.gate.transform(image.crop(r)) for r in keys]).to(DEVICE)
            # Keep the encoder geometry used to train the native local heads.
            if len(x)<8:
                x = torch.cat([x,x[-1:].expand(8-len(x),-1,-1,-1)])
            z = torch.cat(self.views.encode(x,[5,9]),1).half().contiguous()
            m,c = self.views.decode_head("prior",z)
            z,m,c = z[:len(keys)],m[:len(keys)],c[:len(keys)]
            weights = m if residual_scan else m.half().float()
            ranks = infer(self.ridge,descriptor(z,weights.square()))
            result.update(zip(keys,zip(m.half().float().cpu().numpy(),c.half().float().cpu().numpy(),
                                        ranks.cpu().numpy(),strict=True),strict=True))
        return result

    def addition(self,field,shape,original):
        candidates = [(score(self.cfg["oof"],c["x"]),c) for c in propose(*field,shape)]
        for quality,c in sorted(candidates,key=lambda t:-t[0]):
            if quality<.40:
                break
            if c["mask"].any() and isolated(c["mask"],original):
                return Candidate(c["label"],encode(c["mask"]))
        return None

    def build(self,image,raw,field,extra=None):
        detections,scores,table = raw
        shape = image.size[::-1]
        original = [decode(d.png,shape) for d in detections]
        if extra is None:
            extra = self.addition(field,shape,original)
        if extra is not None:
            original.append(decode(extra.png,shape))
            detections = detections+[extra]
        rects = [[box(d.png,shape,s) for s in (2.05,3.5)] for d in detections]
        peaks = windows(field[0],*image.size)
        views = self.crop(image,[b for pair in rects for b in pair]+[b for j in peaks for b in j["coords"]])
        output,occupied = [],[]
        for i,(d,mask,pair) in enumerate(zip(detections,original,rects,strict=True)):
            local = [views[b] for b in pair]
            extra = i==len(scores)
            fixed,label,evidence = repair(mask,d.label,pair,local,field,.5 if extra else self.cfg["threshold"])
            if not extra:
                o = semantic(mask,d.label,d.png,scores,i,field)
                if label==d.label and score(self.cfg["semantic"],o)<.30:
                    continue
                occupied.append(fixed)
                heat,stable,loc,winner,agree = evidence
                gl = o[9] if label==d.label else o[10]
                rank = .5*(local[0][2]+local[1][2])
                ridge = float(rank[label])
                prob = .55*float(loc)+.30*float(gl)+.15*max(ridge,0)
                votes = int(gl==o[10])+int(winner==label)*(1+int(agree))+int(rank.argmax()==label)
                feat = [o[6],heat,stable,o[1],o[2],o[3],prob,gl,ridge,votes,1.]
                if score(self.cfg["shared"],feat)<.30:
                    continue
            else:
                occupied.append(mask)
            output.append(Candidate(label,encode(fixed)))
        busy = np.zeros(shape,bool)
        for m in occupied:
            busy |= m
        jobs = scan(field[0],busy)
        more = self.crop(image,[b for j in jobs for b in j["coords"]],residual_scan=True)
        pool = [c for j in jobs for c in proposals(j,[more[b] for b in j["coords"]],field,shape,occupied,table)]
        best = max(((score(self.cfg["shared"],residual(c)),c) for c in pool),key=lambda t:t[0],default=None)
        if best and best[0]>=.40:
            output.append(Candidate.read(best[1]))
        append_zoom(output,shape,field,peaks,views,self.cfg["small"])
        return output
