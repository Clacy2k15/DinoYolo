"""Two-scale foreground peak search using the shared local decoder."""
import cv2
import numpy as np
from dinoyolo_candidates import Candidate, decode, encode
from dinoyolo_candidates.geometry import isolated,iou
from .teacher_views import score
from .teacher_tail import posterior

def windows(p,w,h):
    heat=cv2.resize(p,(224,224))
    short=min(w,h)
    jobs=[]
    for rank in range(2):
        y,x=map(int,np.unravel_index(heat.argmax(),heat.shape))
        peak=float(heat[y,x])
        if peak<(.16 if rank else .055): break
        _,labels,_,(l,t,u,v)=cv2.floodFill((heat>=peak*.50).astype("uint8"),None,(x,y),2,flags=8)
        span=max(u*w/224,v*h/224)
        cx=(.55*(x+.5)+.45*(l+.5*u))*w/224
        cy=(.55*(y+.5)+.45*(t+.5*v))*h/224
        coords=[]
        for scale,minimum in ((1.85,.0625),(3.30,.125)):
            side=min(short,round(max(short*minimum,scale*span)))
            a=int(np.clip(round(cx-side/2),0,w-side))
            b=int(np.clip(round(cy-side/2),0,h-side))
            coords.append((a,b,a+side,b+side))
        jobs.append(dict(rank=rank,x=(x+.5)*w/224,y=(y+.5)*h/224,peak=peak,span=span/short,coords=coords))
        heat[cv2.dilate((labels==2).astype("uint8"),np.ones((9,9),"uint8"))!=0]=0
        cv2.circle(heat,(x,y),10,0.,-1)
    return jobs

def region(field,cut,x,y,side):
    _,cc,stats,centroids=cv2.connectedComponentsWithStats((field>=cut).astype("uint8"))
    values=[]
    for j,(_,_,w,h,n) in enumerate(stats[1:],1):
        if n<9: continue
        dist=np.linalg.norm(centroids[j]-[x,y])/side
        if dist>.60: continue
        z=cc==j
        values.append((field[z].mean()+.04*np.log(n)-1.15*dist,j))
    return cc==max(values)[1] if values else np.zeros(field.shape,bool)


def build(job,views,full,shape):
    (x,y,r,b),(l,t,u,v)=job["coords"]
    cx,cy=job["x"]-l,job["y"]-t
    side=r-x
    s=np.zeros((v-t,u-l),np.float32)
    s[y-t:b-t,x-l:r-l]=cv2.resize(views[0][0],(r-x,b-y))
    a=cv2.resize(views[1][0],(u-l,v-t))
    g=full[0][t:v,l:u]
    f=.43*s+.43*a+.14*g
    seeds=[region(h,.5,cx,cy,side) for h in (s,a,g)]
    tight,wide,global_mask=seeds
    options=[("mix",region(f,cut,cx,cy,side)) for cut in (.50,.37,.64)]
    options.extend(zip(("small","large","global"),seeds))
    agreement=iou(tight,wide)
    items=[]
    for source,m in options:
        if not m.any() or any(iou(m,c["mask"])>.965 for c in items): continue
        mask=np.zeros(shape,bool)
        mask[t:v,l:u]=m
        probs=np.stack([posterior(views[0][1],mask[y:b,x:r]),posterior(views[1][1],m),posterior(full[1],mask)])
        p=.31*probs[0]+.31*probs[1]+.38*probs[2]
        label=int(p.argmax())
        best=np.sort(p)[-2:]
        area=int(m.sum())
        left,top,w,h=cv2.boundingRect(m.astype("uint8"))
        dist=float(np.hypot(left+w/2-cx,top+h/2-cy)/side)
        rim=(cv2.dilate(m.astype("uint8"),np.ones((5,5),"uint8"))>0)&~m
        means=[h1[m].mean() for h1 in (s,a,g)]
        overlaps=[iou(m,z) for z in seeds]
        contour=float(f[rim].mean()) if rim.any() else 0.
        features=[job["rank"],job["peak"],np.log(area/mask.size),area/(w*h),abs(np.log(w/h)),dist,
                  float(left==0 or top==0 or left+w==u-l or top+h==v-t),*means,
                  f[m].max(),f[m].std(),f[m].mean()-contour,agreement,*overlaps,
                  float(p[label]),best[1]-best[0],probs[:,label].min(),float((probs.argmax(1)==label).sum()),
                  float(source=="mix"),float(source=="global"),np.log(area/(side*side)),min(overlaps)]
        c=dict(source=source,label=label,x=list(map(float,features)),mask=m,score=float(p[label]),
               top=np.argsort(-p)[:3].tolist(),probs=np.sort(p)[-3:][::-1].tolist())
        c["png"]=encode(mask)
        items.append(c)
    for c in items:
        c["x"].append(sum(iou(c["mask"],d["mask"]) for d in items)/(len(items) or 1))
    return items


def append_zoom(items,shape,field,jobs,maps,model):
    if not jobs:
        return
    full = cv2.resize(field[0],shape[::-1]),field[1]
    candidates = [c for j in jobs for c in build(j,[maps[r] for r in j["coords"]],full,shape)]
    ranked = sorted(((score(model,c["x"]),c) for c in candidates),key=lambda t:-t[0])
    if not ranked or ranked[0][0]<.50:
        return
    used = [decode(c.png,shape) for c in items]
    for value,c in ranked:
        if value<.50:
            break
        if isolated(decode(c["png"],shape),used):
            items.append(Candidate.read(c))
            return
