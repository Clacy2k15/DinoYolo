"""Original-window and heat-guided detector proposals sharing the primary detector state."""
import copy
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from dinoyolo_candidates import Candidate, encode
from .detector import (continuous_candidates, geometry, mask_box, overlap,
                       protection_indices, scored)

SIZE = 256
STREAMS = ("old","adaptive","direct")


def check(condition,message):
    if not condition:
        raise ValueError(message)


def windows(scene,pred):
    h,w=scene.shape
    ch,cw=round(.60*h),round(.60*w)
    tiles=[(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]
    # Combine both anomaly branches in original image coordinates.
    a,b=[cv2.resize(t,(128,128),interpolation=cv2.INTER_LINEAR) for t in (scene.a,scene.b)]
    heat=cv2.GaussianBlur(.5*a+.5*b,(7,7),1.5)
    residual=heat.copy()
    masks=pred["masks"].cpu().numpy()
    if len(masks):
        coverage=cv2.resize(masks.any(0).astype("float32"),(128,128),interpolation=cv2.INTER_AREA)
        residual[cv2.dilate(coverage,np.ones((7,7),"uint8"))>0]=-1.
    guided=[]
    for j in range(3):
        # Two uncovered peaks and a closer view of the strongest original peak.
        t=heat if j==2 else residual
        if t.max()<0: continue
        y,x=np.unravel_index(t.argmax(),t.shape)
        side=min(h,w,round((.37 if j==2 else .48)*max(h,w)))
        u=int(np.clip(round((x+.5)*w/128-side/2),0,w-side))
        v=int(np.clip(round((y+.5)*h/128-side/2),0,h-side))
        box=(u,v,u+side,v+side)
        if box not in guided: guided.append(box)
        residual[max(0,y-24):y+25,max(0,x-24):x+25]=-1.
    return tiles,guided


def batch_pixels(bgr,heat,boxes,size):
    """Transfer byte RGB and float heat separately, retaining native OpenCV resizing."""
    pixels = np.empty((len(boxes),size,size,3),np.uint8)
    maps = np.empty((len(boxes),size,size,1),np.float32)
    for sample,guide,(x,y,r,b) in zip(pixels,maps,boxes,strict=True):
        nh,nw,t,l,_ = geometry(b-y,r-x,size)
        if (nh,nw)!=(size,size):
            sample.fill(114)
            guide.fill(0)
        cv2.resize(bgr[y:b,x:r],(nw,nh),dst=sample[t:t+nh,l:l+nw],interpolation=cv2.INTER_LINEAR)
        cv2.resize(heat[y:b,x:r],(nw,nh),dst=guide[t:t+nh,l:l+nw,0],interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(pixels),torch.from_numpy(maps)


def decode(rt,scene,boxes,names):
    inputs = {}
    views = [{} for _ in boxes]
    size = scene.cfg["size"]
    floor = scene.cfg["floor_member"]
    batches = []
    maxima = []
    for name in names:
        fg = name=="L1S"
        pid = scene.anchor.route("d5" if fg else "anchor")[1]
        if pid not in inputs:
            z = rt.normalize_heat(scene.anchor.heat,pid)
            z = cv2.resize(z,scene.shape[::-1],interpolation=cv2.INTER_LINEAR)
            pixels,maps = batch_pixels(scene.anchor.image,z,boxes,size)
            bgr = pixels.to(rt.device)
            # Build the same contiguous NCHW layout as full-frame inference.
            # Use the CPU's exact 256 float values before BF16 autocast.
            lut = torch.from_numpy(np.arange(256,dtype=np.float32)/np.float32(255)).to(rt.device)
            rgb = lut[bgr.permute(0,3,1,2).flip(1).long()]
            inputs[pid] = torch.cat((rgb.contiguous(),maps.to(rt.device).permute(0,3,1,2)),1).contiguous()
        width = 1 if fg else len(scene.table)
        scores = []
        for start in range(0,len(boxes),4):
            pred,proto = rt.members[name].decode_batch(inputs[pid][start:start+4],pid)
            scores.append(pred[:,4:4+width].amax((1,2)))
            batches.append((name,width,start,pred,proto))
        maxima.append(torch.cat(scores))
    # NMS cannot keep a proposal below its input confidence floor. Wait for
    # all member maxima together, before running NMS and mask decoding.
    available = (torch.stack(maxima)>=floor).cpu().numpy()
    possible = available.sum(axis=0)>=2
    for name,width,start,pred,proto in batches:
        member = names.index(name)
        for i,(x,y,r,b) in enumerate(boxes[start:start+4]):
            if not possible[start+i]:
                continue
            if not available[member,start+i]:
                v = dict(scores=[],class_probs=[],mask_probs=[])
            else:
                v = continuous_candidates(pred[i:i+1],proto[i],(b-y,r-x),width,floor,
                                          scene.cfg["long_side"],size=size)
                if name=="L1S":
                    v["class_probs"] = np.zeros((len(v["scores"]),len(scene.table)),np.float32)
            views[start+i][name] = v
    return views


def infer_window(scene,box,views,names,point,opt,maps):
    rt=scene.models
    x,y,r,b=box
    h,w=scene.shape
    if sum(bool(len(v["scores"])) for v in views.values())<2:
        return []
    s=copy.copy(scene)
    s.rgb=np.ascontiguousarray(scene.rgb[y:b,x:r])
    s.shape=s.rgb.shape[:2]
    s.a,s.b=[m[y:b,x:r] for m in maps]
    s.heat_native=(s.b,s.a)
    s.visual,s.heat_grids,s.mask_groups,s.grouped,s.rendered,s.prepared={},{},{},{},{},{}
    s.views=lambda members,flip,window=None: [views[n] for n in members]
    low=dict(point,threshold=point["threshold"]*.54,min_votes=1,fallback_threshold=None)
    groups,_ = s.groups(names,low)
    # A verifier probability cannot exceed one. Suppression can remove
    # members but cannot create a new two-vote cluster.
    gamma = low.get("gamma",0.)
    if 0<=gamma<1 and not any(votes>=2 and value**(1-gamma)>=low["threshold"]-1e-12
                              for value,_,_,_,votes in groups):
        return []
    raw,_=scored(s,names,low,rt.fit,need_labels=False)
    if not np.any(raw["votes"]>=2):
        return []
    local=s.masks_v2(rt.refiner,raw,point,names,opt)
    # Run the same full suppression before filtering by votes. Local labels
    # and GPU copies of native masks are never consumed by the window path.
    keep=protection_indices(local,raw["scores"],point,opt["post_iom"])
    out=[]
    for j in keep:
        if raw["votes"][j]<2: continue
        m=local[j]
        l,t,rr,bb=mask_box(m)
        # Exclude masks truncated by a crop seam but allow real image borders.
        if (x>0 and l<=2) or (y>0 and t<=2) or (r<w and r-x-rr<=2) or (b<h and b-y-bb<=2): continue
        full=np.zeros((h,w),bool)
        full[y:b,x:r]=m
        if not full.any(): continue
        out.append(dict(mask=full,votes=int(raw["votes"][j]),score=float(raw["scores"][j]),
                        probs=raw["class_probs"][j],box=box))
    return out


FIELDS=("score votes heat_crop baseline gate label_conf real_logit log_area fill aspect edge "
        "contrast texture heat_a hot_a delta_a heat_b hot_b delta_b agreement agreement2 "
        "agreement_avg class_support support both_sources").split()


def describe(rgb,maps,items,gate):
    h,w=rgb.shape[:2]
    for j,c in enumerate(items):
        m=c["mask"]
        x,y,r,b=mask_box(m)
        a,t,u,v=c["box"]
        size=np.sqrt(m.sum())
        pad=max(4,min(36,round(size*.14)))
        sl=np.s_[max(0,y-pad):b+pad,max(0,x-pad):r+pad]
        z=m[sl]
        ring=(cv2.dilate(z.astype("uint8"),np.ones((2*pad+1,2*pad+1),"uint8"))>0)&~z
        img=rgb[sl].astype("float32")
        pixels=img[z]
        bg=img[ring] if ring.any() else pixels
        color=np.linalg.norm(pixels.mean(0)-bg.mean(0))/128.
        texture=np.log((pixels.std(0).mean()+3)/(bg.std(0).mean()+3))
        edge=min((x-a)/(u-a),(u-r)/(u-a),(y-t)/(v-t),(v-b)/(v-t))
        values=[c["score"],c["votes"]/4,float(c["source"]=="heat"),float(c["source"]=="base"),
                gate,c["confidence"],c["visual"],np.log(m.mean()),m.sum()/((r-x)*(b-y)),
                abs(np.log((r-x)/(b-y))),edge,color,texture]
        for layer in maps:
            f=layer[sl]
            fg=f[z]
            values.extend([fg.mean(),np.quantile(fg,.9),fg.mean()-(f[ring].mean() if ring.any() else fg.mean())])
        matches=[]
        for k,o in enumerate(items):
            if k==j or (c["source"]==o["source"] and c["box"]==o["box"]): continue
            iou,iom=overlap(m,o["mask"])
            matches.append((iou,int(o["label"]==c["label"]),o["source"]))
        hits=[i for i in matches if i[0]>=.25]
        ranking=sorted([i[0] for i in matches]+[0.,0.],reverse=True)
        values.extend([ranking[0],ranking[1],sum(i[0] for i in hits)/max(1,len(hits)),
                      sum(i[1] for i in hits)/max(1,len(hits)),len(hits),
                      float(len({c["source"]}|{i[2] for i in hits})>=2)])
        check(len(values)==len(FIELDS) and np.isfinite(values).all(),"Feature vector")
        c["x"]=list(map(float,values))


def region(heat, x, y, threshold):
    binary = np.ascontiguousarray(heat >= threshold, dtype=np.uint8)
    _, binary, _, box = cv2.floodFill(binary, None, (x,y), 2, flags=8)
    return binary == 2, box


def residual(scene, originals):
    h,w = scene.shape
    a,b = [cv2.resize(t, (SIZE,SIZE), interpolation=cv2.INTER_LINEAR) for t in (scene.a,scene.b)]
    # Undo compression in the two branches before combining their evidence.
    heat = .5*(a/np.maximum(1-a,.001)+b/np.maximum(1-b,.001))
    heat = cv2.GaussianBlur(heat,(5,5),.95)
    valid = np.ones(heat.shape, bool)
    if originals:
        union = np.logical_or.reduce([o["mask"] for o in originals])
        small = cv2.resize(union.astype("float32"), (SIZE,SIZE), interpolation=cv2.INTER_AREA)
        valid = cv2.dilate(small,np.ones((7,7),"uint8")) == 0
    background = float(np.median(heat))
    work = np.where(valid,heat,-1.)
    boxes, direct, peaks = [], [], []
    for rank in range(3):
        y,x = map(int,np.unravel_index(work.argmax(),work.shape))
        value = float(work[y,x])
        if value <= background+1.e-6: break
        peaks.append((x,y,value))
        middle, (l,t,bw,bh) = region(heat,x,y,background+.50*(value-background))
        # Two scales per region. The narrow view tracks the component extent,
        # and the larger context is useful for elongated or ambiguous defects.
        if rank < 2:
            span = max(bw,bh)/SIZE
            for scale in (np.clip(3.2*span,.22,.42),np.clip(5.*span,.65,.86)):
                side = min(h,w,round(max(h,w)*scale))
                cx = (.65*(x+.5)+.35*(l+bw/2))*w/SIZE
                cy = (.65*(y+.5)+.35*(t+bh/2))*h/SIZE
                u = int(np.clip(round(cx-side/2),0,w-side))
                v = int(np.clip(round(cy-side/2),0,h-side))
                box = (u,v,u+side,v+side)
                if box not in boxes: boxes.append(box)
        for ratio in (.32,.50,.70):
            m = middle if ratio == .50 else region(heat,x,y,background+ratio*(value-background))[0]
            if not (3 <= m.sum() <= .18*m.size): continue
            if (m & ~valid).sum() > .45*m.sum(): continue
            if any(overlap(m,c["small"])[0]>.93 for c in direct): continue
            mask = cv2.resize(m.astype("float32"),(w,h),interpolation=cv2.INTER_LINEAR) >= .5
            if not mask.any(): continue
            direct.append(dict(mask=mask,small=m,source="direct",box=(0,0,w,h),votes=0,
                               score=value/(1+value),ratio=ratio,rank=rank))
        work[cv2.dilate(middle.astype("uint8"),np.ones((9,9),"uint8"))>0] = -1.
        cv2.circle(work,(x,y),int(np.clip(max(bw,bh)*.55,19,45)),-1.,-1)
    return boxes,direct,peaks


def annotate(scene, items, maps, originals, point, gate):
    # Only spatially isolated objects can be appended. Keep rejected geometry
    # out of the confidence model, both during training and at inference.
    pool = []
    for c in items:
        c["pairs"] = [list(map(float,overlap(c["mask"],o["mask"]))) for o in originals]
        if all(iou<.20 and iom<.50 for iou,iom in c["pairs"]):
            pool.append(c)
    if not pool: return []
    roi, visual = scene.roi_values([c["mask"] for c in pool],[mask_box(c["mask"]) for c in pool])
    for c,p,v in zip(pool,roi,visual,strict=True):
        c["confidence"] = float(np.max(p))
        c["visual"] = float(np.asarray(v).item())
        if c["source"]=="direct":
            c["label"] = int(scene.table[np.argmax(p)])
        else:
            probs = c["probs"][None,:]
            sample = dict(roi=np.asarray([p]), class_probs=probs, scores=np.array([c["score"]]),
                          classes=scene.table[probs.argmax(1)])
            c["label"] = int(scene.labels(sample,[point["beta"]])[0][0])
    describe(scene.rgb,maps,pool,float(gate))
    for c in pool:
        # Separate branches never use each other's predictions.
        c["x"].extend([float(not originals),float(c.get("rank",0)),float(c.get("ratio",0.))])
    return pool


BASE_COLS=[0,1,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,25,26,27]
LOCAL=["old","adaptive","direct","edge_gain","edge_fraction","ring_change","core_change",
       "solidity","compactness","core_ratio","largest_share"]
SPATIAL=["other_source","other_scale","same_label","iou_second","containment","family_count",
         "same_label_count","detector_iou","direct_iou","agreement_mean","size_similarity"]


def local(rgb,mask):
    # Restrict all pixel processing to the native bounding region and a margin.
    x,y,w,h=cv2.boundingRect(mask.view(np.uint8))
    width=int(np.clip(round(np.sqrt(mask.sum())*.045),1,10))
    pad=3*width+3
    crop=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    roi=rgb[crop]
    m=np.ascontiguousarray(mask[crop],dtype=np.uint8)
    small=np.ones((2*width+1,)*2,np.uint8)
    core=cv2.erode(m,small)>0
    dilation=cv2.dilate(m,small)
    border=(dilation>0)&~core
    band=(cv2.dilate(dilation,small)>0)&(dilation==0)
    inside=m>0
    ring=(dilation>0)&~inside
    gray=cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY).astype(np.float32)
    sm=cv2.GaussianBlur(gray,(5,5),1.)
    grad=cv2.magnitude(cv2.Sobel(sm,cv2.CV_32F,1,0),cv2.Sobel(sm,cv2.CV_32F,0,1))
    context=grad[band] if band.any() else grad.ravel()
    boundary=grad[border] if border.any() else grad.ravel()
    mu=roi[inside].mean(0)
    def color(zone):
        return float(np.linalg.norm(roi[zone].mean(0)-mu)/128.) if zone.any() else 0.
    contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(np.concatenate(contours))
    hull_area=cv2.contourArea(hull)
    areas=[cv2.contourArea(c) for c in contours]
    perimeter=sum(cv2.arcLength(c,True) for c in contours)
    return [np.log((boundary.mean()+3)/(context.mean()+3)),
            (boundary>np.quantile(context,.8)).mean(),color(ring),color(core),
            sum(areas)/max(1.,hull_area),4*np.pi*inside.sum()/max(1.,perimeter**2),
            core.sum()/inside.sum(),max(areas)/max(1.,sum(areas))]


def descriptor(rgb,pool):
    entries=[]
    for name in STREAMS:
        for j,c in enumerate(pool[name]):
            x=c["x"]
            box=c["box"]
            scale=np.sqrt((box[2]-box[0])*(box[3]-box[1]))
            family=("guided" if x[2] else "tile") if name=="old" else name
            m=c["mask"]
            check(m.shape==rgb.shape[:2] and m.dtype==bool and m.any(),"Mask")
            area=int(m.sum())
            l,t,w,h=cv2.boundingRect(m.view(np.uint8))
            base=[x[i] for i in BASE_COLS]+[float(name==k) for k in STREAMS]+local(rgb,m)
            entries.append(dict(key=name,index=j,label=c["label"],scale=scale,family=family,
                                mask=m,area=area,rect=(l,t,l+w,t+h),base=base))
    links=[[] for _ in entries]
    for i,a in enumerate(entries):
        for j in range(i):
            b=entries[j]
            cross=a["family"]!=b["family"]
            zoom=(a["key"]!="direct" and b["key"]!="direct" and
                  max(a["scale"],b["scale"])>=1.25*min(a["scale"],b["scale"]))
            # The three thresholds of a direct heat peak cannot vote for each other.
            if not (cross or zoom): continue
            box=[op(x,y) for op,x,y in zip([max,max,min,min],a["rect"],b["rect"],strict=True)]
            l,t,u,v=box
            if u<=l or v<=t: continue
            inter=np.count_nonzero(a["mask"][t:v,l:u]&b["mask"][t:v,l:u])
            if not inter: continue
            iou=inter/(a["area"]+b["area"]-inter)
            iom=inter/min(a["area"],b["area"])
            size=min(a["area"],b["area"])/max(a["area"],b["area"])
            for index,other in ((i,b),(j,a)):
                links[index].append((iou,iom,size,cross,zoom,a["label"]==b["label"],other["family"]))
    result=[]
    for a,neighbors in zip(entries,links,strict=True):
        best={}
        for p in neighbors:
            family=p[-1]
            if family not in best or p[0]>best[family][0]: best[family]=p
        ordered=sorted(best.values(),key=lambda z:-z[0])
        support=[p for p in ordered if p[0]>=.25]
        geo=[max((p[0] for p in neighbors if p[k]),default=0.) for k in (3,4,5)]
        geo.extend([ordered[1][0] if len(ordered)>1 else 0.,
                    max((p[1] for p in neighbors),default=0.),len(support),
                    len({p[-1] for p in neighbors if p[5] and p[0]>=.25}),
                    max((p[0] for p in neighbors if p[-1]!="direct"),default=0.),
                    best["direct"][0] if "direct" in best else 0.,
                    sum(p[0] for p in support)/max(1,len(support)),ordered[0][2] if ordered else 0.])
        values=list(map(float,a["base"]+geo))
        check(len(values)==len(BASE_COLS)+len(LOCAL)+len(SPATIAL) and np.isfinite(values).all(),"Fields")
        result.append(dict(key=a["key"],index=a["index"],x=values))
    return result


def predict(model,rows):
    if not len(rows): return []
    x=np.asarray(rows,dtype=np.float64)
    z=((x-model["mean"])/model["scale"]).clip(-4,4)
    logits=z@model["coef"]+model["intercept"]
    return (1/(1+np.exp(-logits.clip(-35,35)))).tolist()


def separated(pairs):
    return all(iou<.20 and iom<.50 for iou,iom in pairs)


def original_choice(scene,base,originals,names,point,opt,maps,score,ranker):
    tiles,guided=windows(scene,base)
    boxes=tiles+guided
    crops=[]
    for i,(box,v) in enumerate(zip(boxes,decode(scene.models,scene,boxes,names),strict=True)):
        for item in infer_window(scene,box,v,names,point,opt,maps):
            item["source"]="tile" if i<len(tiles) else "heat"
            crops.append(item)
    if not crops: return None,[]
    pairs=[[overlap(c["mask"],a["mask"]) for a in originals] for c in crops]
    if not any(separated(p) for p in pairs):
        return None,[]
    items=originals+crops
    roi,visual=scene.roi_values([c["mask"] for c in items],[mask_box(c["mask"]) for c in items])
    cp=np.stack([c["probs"] for c in crops])
    preds=dict(scores=np.asarray([c["score"] for c in crops]),roi=np.asarray(roi[len(originals):]),
               class_probs=cp,classes=scene.table[cp.argmax(1)])
    for c,label in zip(crops,scene.labels(preds,[point["beta"]])[0],strict=True): c["label"]=int(label)
    for c,p,z in zip(items,roi,visual,strict=True):
        c["confidence"]=float(np.max(p))
        c["visual"]=float(np.asarray(z).item())
    describe(scene.rgb,maps,items,float(score))
    scores=predict(ranker,[c["x"] for c in crops])
    i=max((j for j,p in enumerate(pairs) if separated(p) and scores[j]>=.40),
          key=scores.__getitem__,default=None)
    eligible=[dict(c,x=c["x"]+[float(not originals),0.,0.])
              for c,p in zip(crops,pairs,strict=True) if separated(p)]
    return (None if i is None else (i,crops[i])),eligible


class WindowSearch:
    def __init__(self,root,fold):
        self.data = json.loads((Path(root)/"windows.json").read_bytes())[str(fold)]

    def predict(self,scene,base,labels,gate):
        rt = scene.models
        names,point,opt = rt.names,rt.point,rt.option
        h,w = scene.shape
        originals = [dict(mask=m,box=(0,0,w,h),source="base",label=v.label,
                          votes=int(base["votes"][i]),score=float(base["scores"][i]))
                     for i,(m,v) in enumerate(zip(base["masks"].cpu().numpy(),labels,strict=True))]
        maps = [cv2.resize(m,(w,h)) for m in (scene.a,scene.b)]
        old,eligible = original_choice(scene,base,originals,names,point,opt,maps,gate,self.data["rank"])
        boxes,direct,_ = residual(scene,originals)
        items = []
        if boxes:
            for rect,views in zip(boxes,decode(rt,scene,boxes,names),strict=True):
                for item in infer_window(scene,rect,views,names,point,opt,maps):
                    item["source"] = "heat"
                    items.append(item)
        adaptive = annotate(scene,items,maps,originals,point,gate)
        if old is None:
            model = self.data["adaptive"]
            values = predict(model,[[v["x"][j] for j in model["cols"]] for v in adaptive])
            if not values or max(values)<.40:
                return None
            selected = adaptive[int(np.argmax(values))]
        else:
            selected = old[1]
        # Direct evidence is only needed when an addition reaches the final vote.
        pool = dict(old=eligible,adaptive=adaptive,direct=annotate(scene,direct,maps,originals,point,gate))
        for r in descriptor(scene.rgb,pool):
            if pool[r["key"]][r["index"]]["mask"] is selected["mask"]:
                x = r["x"]
                model = self.data["boundary"]
                p = predict(model,[x[:len(model["coef"])]])[0]
                if p>=.25 or x[-len(SPATIAL)+SPATIAL.index("same_label")]>=.50:
                    return Candidate(selected["label"],encode(selected["mask"]))
                return None
        raise ValueError("Missing eligible proposal")
