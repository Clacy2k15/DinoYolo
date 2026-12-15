"""Original tile, confidence, two-decoder and three-view policy. No dataset input."""
import math
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F
from dinoyolo_candidates import Candidate, Proposal, View, decode, encode, fuse
from dinoyolo_candidates.geometry import box, connected, isolated, iou, project
from dinoyolo_candidates.local import whiten
from .gate import verified, Rescue
from .scene import SceneHead

N, T = 200, 112
ORIGINS = ((0,0),(88,0),(0,88),(88,88))


def posterior(classes, mask):
    w = cv2.resize(mask.astype(np.float32),(28,28),interpolation=cv2.INTER_AREA)
    return (classes*w[None]).sum((1,2))/max(1.e-8,w.sum())


def mosaic(m):
    out=np.zeros((N,N),np.float32)
    weight=np.zeros_like(out)
    for i,(x,y) in enumerate(ORIGINS):
        taper=np.ones(T,np.float32)
        taper[:24]=np.linspace(.04,.96,24)
        a=taper if x else taper[::-1]
        b=taper if y else taper[::-1]
        w=b[:,None]*a[None]
        out[y:y+T,x:x+T]+=cv2.resize(m[i],(T,T))*w
        weight[y:y+T,x:x+T]+=w
    return out/weight


def vote(mask,cls):
    score=np.zeros(69,np.float32)
    mass=0
    for i,(x,y) in enumerate(ORIGINS):
        piece=mask[y:y+T,x:x+T]
        n=np.count_nonzero(piece)
        if n:
            score+=n*posterior(cls[i],piece)
            mass+=n
    return score/max(mass,1)


def segments(heat):
    previous=[]
    for cut in (.46,.30,.65):
        n,labels,stats,_=cv2.connectedComponentsWithStats((heat>=cut).astype("uint8"))
        ranked=[]
        for j in np.argsort(-stats[1:,4])[:16]+1:
            x,y,w,h,a=map(int,stats[j])
            if not 4<=a<=.48*N*N: continue
            m=labels==j
            ranked.append((float(heat[m].max())+.015*np.log(a),int(j),(x,y,w,h,a)))
        for _,j,info in sorted(ranked,reverse=True)[:4]:
            m=labels==j
            if any(np.count_nonzero(m&v)>.93*np.count_nonzero(m|v) for v in previous): continue
            previous.append(m)
            yield cut,m,info


def generate(shape,base,full,plain,special):
    g=cv2.resize(full[0],(N,N))
    p=mosaic(plain[0]) if plain is not None else g
    s=mosaic(special[0])
    arms=dict(global_only=g,plain=.35*g+.65*p,special=.25*g+.75*s,mix=.30*g+.22*p+.48*s)
    if plain is None: arms=dict(special=.25*g+.75*s)
    prior=[decode(c["png"],shape) for c in base]
    result=[]
    for arm,field in arms.items():
        if arm=="global_only" and base: continue
        for cut,m,(x,y,w,h,a) in segments(field):
            native=cv2.resize(m.astype("float32"),shape[::-1])>=.50
            if not native.any() or not isolated(native,prior): continue
            pg=posterior(full[1],m)
            pp=vote(m,plain[1]) if plain is not None else pg
            ps=vote(m,special[1])
            if arm=="global_only": prob=pg
            elif arm=="plain": prob=.5*(pg+pp)
            elif arm=="special": prob=.45*pg+.55*ps
            else: prob=.38*pg+.22*pp+.40*ps
            label=int(prob.argmax())
            ring=(cv2.dilate(m.astype("uint8"),np.ones((7,7),"uint8"))>0)&~m
            vals=field[m]
            feat=[cut,vals.mean(),vals.max(),vals.std(),vals.mean()-field[ring].mean(),np.log(a/N**2),
                  a/(w*h),abs(np.log(w/h)),float(x==0 or y==0 or x+w==N or y+h==N),
                  prob[label],prob[label]-np.sort(prob)[-2],field.max()-vals.max()]
            for other,cls in [(g,pg),(p,pp),(s,ps)]:
                z=other[m]
                feat.extend([z.mean(),z.max(),float((z>=.5).mean()),cls[label],float(cls.argmax()==label)])
            result.append(dict(arm=arm,label=label,x=list(map(float,feat)),score=float(prob[label]),png=encode(native)))
    return result


def evidence(base,field,shape):
    g,p,s=field
    heat=[cv2.resize(g[0],(N,N)),mosaic(p[0]),mosaic(s[0])]
    output=[]
    for c in base:
        m=decode(c["png"],shape)
        w=cv2.resize(m.astype("float32"),(N,N),interpolation=cv2.INTER_AREA)
        z=w>.05
        label=c["label"]
        probs=[posterior(g[1],m),vote(z,p[1]),vote(z,s[1])]
        l,t,u,v=c["png"][:4]
        x=[np.log(m.sum()/m.size),m.sum()/((u-l)*(v-t)),abs(np.log((u-l)/(v-t))),len(base)]
        overlap=[]
        for a,b in zip(heat,probs,strict=True):
            x.extend([(w*a).sum()/w.sum(),a[z].max(),b[label],b.max()-b[label]])
            overlap.append(float((w*(a>.5)).sum()/w.sum()))
        x.extend([np.mean(overlap),sum(int(b.argmax()==label) for b in probs)])
        output.append(list(map(float,x)))
    return output


def proposals(views,shape,existing):
    a,b,c=views
    maps3=[cv2.resize(a,(200,200)),mosaic(b),mosaic(c)]
    heat=.4*maps3[0]+.3*maps3[1]+.3*maps3[2]
    for m in existing:
        p=decode(m["png"],shape)
        mask=cv2.resize(p.astype("float32"),(200,200),interpolation=cv2.INTER_AREA)>.05
        heat[cv2.dilate(mask.astype("uint8"),np.ones((7,7),"uint8"))>0]=0
    result=[]
    for j in range(2):
        y,x=np.unravel_index(heat.argmax(),heat.shape)
        peak=heat[y,x]
        if peak<(.26 if not existing else .38): break
        _,lab=cv2.connectedComponents((heat>=max(.16,.50*peak)).astype("uint8"))
        blob=lab==lab[y,x]
        z=cv2.resize(blob.astype("float32"),shape[::-1])>.5
        if z.any():
            result.append(dict(png=encode(z),peak=float(peak),sources=[float(m[y,x]) for m in maps3]))
        heat[cv2.dilate(blob.astype("uint8"),np.ones((15,15),"uint8"))>0]=0
    return result


def recovered(c,shape,views,existing):
    prior=decode(c["png"],shape)
    l,t,r,b=views[-1][0]
    m=prior[t:b,l:r]
    maps=[]
    probs=[]
    for (x,y,u,v),p,cls in views:
        z=np.zeros_like(m,np.float32)
        z[y-t:v-t,x-l:u-l]=cv2.resize(p,(u-x,v-y))
        maps.append(z)
        probs.append(posterior(cls,prior[y:v,x:u]))
    mean=np.mean(maps,0)
    out=connected(mean>.45,m)
    if not out.any(): return
    mask=np.zeros(shape,bool)
    mask[t:b,l:r]=out
    if not isolated(mask,existing): return
    conf=np.mean(probs,0)
    label=int(conf.argmax())
    pair=float(np.mean([iou(maps[i]>.5,maps[(i+1)%3]>.5) for i in range(3)]))
    support=iou(out,m)
    quality=float(.30*pair+.20*support+.25*conf[label]+.25*c["peak"])
    if pair<.22 or support<.20 or conf[label]<.40: return
    return mask,label,quality,[pair,support,float(conf[label]),c["peak"]]


class Decoder(Rescue):
    def __init__(self):
        super().__init__()
        self.classes = nn.Conv2d(96,69,1)

    def forward(self,x):
        z = self.reduce(x-.55*x.mean((2,3),keepdim=True))
        h = z+self.local(z)
        return F.pixel_shuffle(self.mask(h),2)[:,0].float(), self.classes(h).float()


def score(model,feat):
    z = np.clip((np.asarray(feat)-model["mu"])/model["scale"],-5,5)
    logit = float(z@model["coef"]+model["intercept"])
    return 1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))


def confidence(models,c):
    x = c["x"]
    arm = c["arm"]
    if arm=="global_only": x=x[:12]
    elif arm=="plain": x=x[:22]
    elif arm=="special": x=x[:17]+x[22:]
    return score(models[arm],x)


def feats(views,candidate,shape):
    mask = decode(candidate.png,shape)
    l,t,r,b = views[-1].box
    maps = list(project([v.mask for v in views],[v.box for v in views]))
    probs = np.stack([posterior(v.probabilities,mask[y:w,x:u])
                      for v in views for x,y,u,w in [v.box]])
    avg = probs.mean(0)
    winner = int(avg.argmax())
    pair = float(np.mean([iou(maps[j]>.5,maps[(j+1)%3]>.5) for j in range(3)]))
    return (pair,iou(mask[t:b,l:r],np.mean(maps,0)>.5),float(avg[candidate.label]),
            float(avg[winner]),int((probs.argmax(1)==winner).sum()),winner)


class TileViews:
    def __init__(self,root,fold,gate):
        config = json.loads((Path(root)/"multiscale.json").read_bytes())[str(fold)]
        self.gate = gate
        self.policy = config["policy"]
        self.quality = config["quality"]
        self.models = config["models"]
        self.heads = {}
        name = f"tiles{fold}.pt"
        state = verified(root,name,config["digest"])
        for key,weights in state.items():
            model = SceneHead() if key=="main" else Decoder()
            model.load_state_dict(weights)
            self.heads[key] = model.requires_grad_(False).eval().to(DEVICE,memory_format=torch.channels_last)

    def encode(self,images,layers):
        encoder = self.gate.encoder
        # Stage 2 tiles use one patch grid. In eval mode all blocks share
        # its rotary embedding, and no later block can affect earlier taps.
        if encoder.training:
            raise RuntimeError("Tile inference requires eval mode")
        with autocast_context():
            x,(height,width) = encoder.prepare_tokens_with_masks(images)
            rope = encoder.rope_embed(H=height,W=width) if encoder.rope_embed is not None else None
            out = []
            for i,block in enumerate(encoder.blocks):
                x = block(x,rope)
                if i in layers:
                    out.append(x)
                if i == layers[-1]:
                    break
        if layers==[5,9]:
            out = [z.to(FAST_DTYPE) for z in out]
        return [F.layer_norm(z[:,5:].float(),(768,)).transpose(1,2).reshape(len(images),768,28,28) for z in out]

    def decode_head(self,key,x):
        z = whiten(x).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
        with autocast_context():
            m,c = self.heads[key](z)
        return m.sigmoid(),c.softmax(1)

    def fields(self,images,tokens,main):
        # Keep the encoder batch width stable. Padded rows are discarded.
        for i in range(0,len(images),3):
            tiles = []
            for image in images[i:i+3]:
                w,h = image.size
                a,b = round(.56*w),round(.56*h)
                tiles.extend(self.gate.transform(image.crop((x,y,x+a,y+b)))
                             for y in (0,h-b) for x in (0,w-a))
            pixels = torch.stack(tiles+[tiles[-1]]*(12-len(tiles))).to(DEVICE)
            z = torch.cat(self.encode(pixels,[5,9]),1)[:len(tiles)].half().contiguous()
            shared = whiten(z).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
            decoded = []
            for key in ("plain","special"):
                with autocast_context():
                    m,c = self.heads[key](shared)
                decoded.append(tuple(t.half().float().cpu().numpy() for t in (m.sigmoid(),c.softmax(1))))
            for j in range(len(tiles)//4):
                k = i+j
                raw = F.layer_norm(tokens[k][:,[3,7],5:].float(),(768,))
                x = raw.permute(0,1,3,2).reshape(1,1536,28,28).half()
                m,c = self.decode_head("plain",x.contiguous() if main[k] else x)
                full = tuple(t[0].half().float().cpu().numpy() for t in (m,c))
                yield float(m.max()),(full,*(tuple(t[4*j:4*j+4] for t in pair) for pair in decoded))

    def crop_outputs(self,images,primary,auxiliary):
        # Allocate each distinct ROI once. Pairs take two rows and plain views fill spare rows.
        paired = list(dict.fromkeys(auxiliary))
        needed = set(primary)
        single = [key for key in dict.fromkeys(primary) if key not in paired]
        main,aux = {},{}
        weights = np.array([.30,.30,.20,.20],np.float32)
        while paired or single:
            pair,paired = paired[:4],paired[4:]
            room = 8-2*len(pair)
            tail,single = single[:room],single[room:]
            rects = pair+tail
            values = [self.gate.transform(images[i].crop(r)) for i,r in rects]
            values.extend(x.flip(2) for x in values[:len(pair)])
            x = torch.stack(values+[values[-1]]*(8-len(values))).to(DEVICE)
            z = self.encode(x,[3,5,7,9,11] if pair else [3,7,11])
            shared = torch.cat(z[::2] if pair else z,1).half()
            if needed.intersection(rects):
                m,c = self.decode_head("main",shared.contiguous())
                masks = m[:len(rects)].half().float().cpu().numpy()
                classes = c[:len(rects)].half().float().cpu().numpy()
                for j,b in enumerate(rects):
                    if b in needed:
                        main[b] = View(b[1],masks[j],classes[j])
            if not pair:
                continue
            # The mirrored auxiliary branch historically used channels-last reductions.
            m,c = self.decode_head("main",shared)
            a,g = self.decode_head("prior",torch.cat(z[1::2],1).half())
            def orient(t):
                return [t[:len(pair)],t[len(rects):len(rects)+len(pair)].flip(-1)]
            def expand(t):
                return F.interpolate(t[:,None],size=(112,112),mode="bilinear")[:,0]
            fields = torch.stack(orient(expand(m))+orient(expand(a)),1).half().float().cpu().numpy()
            probs = torch.stack(orient(c)+orient(g),1).half().float().cpu().numpy()
            for j,b in enumerate(pair):
                aux[b] = View(b[1],np.einsum("i,ijk->jk",weights,fields[j]),
                              np.einsum("i,ijkl->jkl",weights,probs[j]))
        return main,aux

    @staticmethod
    def requests(image,items,fields):
        shape = image.size[::-1]
        extra = proposals([v[0] for v in fields],shape,[v.record() for v in items])
        def boxes(png):
            return tuple(box(png,shape,s) for s in (1.70,2.75,4.25))
        old = [boxes(c.png) for c in items]
        new = [boxes(c["png"]) for c in extra]
        primary = [b for group in old for b in group]
        compete = len(items)>1
        auxiliary = ([] if not compete else primary)+[b for group in new for b in group]
        return (primary,auxiliary),(shape,items,extra,old,new,compete)

    @staticmethod
    def combine(layout,main,aux):
        shape,items,extra,old,new,compete = layout
        jobs = []
        for c,rects in zip(items,old,strict=True):
            evidence = feats([aux[b] for b in rects],c,shape) if compete else ()
            jobs.append(Proposal(c,tuple(main[b] for b in rects),evidence))
        prior = [decode(c.png,shape) for c in items]
        accepted = []
        for c,rects in zip(extra,new,strict=True):
            views = [(b,aux[b].mask,aux[b].probabilities) for b in rects]
            option = recovered(c,shape,views,prior)
            if option is not None:
                mask,label,q,_ = option
                accepted.append((q,Candidate(label,encode(mask))))
        return fuse(shape,jobs,max(accepted,key=lambda x:x[0],default=None))

    def select(self,image,anchors,score_value,peak,fields):
        shape = image.size[::-1]
        main = score_value>=self.gate.threshold
        width,cut = self.policy
        active = main or (score_value>=self.gate.threshold-width and peak>=cut)
        if not main and anchors:
            raise ValueError("Non-NG input cannot have original anchors")
        rows = [c.record() for c in anchors]
        pool = generate(shape,rows,*fields)
        selected = [c for c,x in zip(anchors,evidence(rows,fields,shape),strict=True) if score(self.quality,x)>=.30]
        if active:
            arm = "plain" if main else "mix"
            best = max(((confidence(self.models,c),c) for c in pool if c["arm"]==arm),
                       key=lambda p:p[0],default=None)
            if best is not None and best[0]>=.40:
                selected.append(Candidate.read(best[1]))
        return selected,pool,active

    @torch.inference_mode()
    def predict_many(self,images,anchors,scores,tokens):
        if not 1<=len(images)<=12 or any(len(v)!=len(images) for v in (anchors,scores,tokens)):
            raise ValueError("Invalid batch of forwarded images")
        primary,auxiliary = [],[]
        layouts,outputs = {},[]
        main = [s>=self.gate.threshold for s in scores]
        for i,(peak,fields) in enumerate(self.fields(images,tokens,main)):
            source = anchors[i]
            # The native proposals consume the same full-image field as the tile selector.
            current = source(fields[0]) if callable(source) else source
            selected,pool,active = self.select(images[i],current,scores[i],peak,fields)
            outputs.append((selected,[],pool,active))
            if active:
                (old,new),layouts[i] = self.requests(images[i],selected,fields)
                primary.extend((i,b) for b in old)
                auxiliary.extend((i,b) for b in new)
        base,mirrored = self.crop_outputs(images,primary,auxiliary)
        for i,layout in layouts.items():
            plain = {b:v for (k,b),v in base.items() if k==i}
            aux = {b:v for (k,b),v in mirrored.items() if k==i}
            outputs[i][1].extend(self.combine(layout,plain,aux))
        return outputs
