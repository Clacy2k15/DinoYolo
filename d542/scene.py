"""Scene decoder and fold-specific kernel classifiers sharing a frozen backbone."""
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from device import DEVICE, FAST_DTYPE, autocast_context
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from dinoyolo_candidates.geometry import box, decode
from dinoyolo_candidates.local import LocalPrediction, classify, roi, whiten
from dinoyolo_candidates.selection import Scene, prepare, finish
from dinoyolo_candidates.pipeline import Result, _zoom
from .gate import verified


class SceneHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(2304,192,1,groups=3,bias=False), nn.GroupNorm(12,192), nn.GELU(),
            nn.Conv2d(192,128,1,bias=False), nn.GroupNorm(8,128), nn.GELU())
        self.delta = nn.Sequential(
            nn.Conv2d(128,128,3,padding=1,groups=8,bias=False), nn.GroupNorm(8,128),
            nn.GELU(), nn.Identity(), nn.Conv2d(128,128,1))
        self.mask = nn.Sequential(
            nn.Conv2d(128,192,1), nn.PixelShuffle(2), nn.GroupNorm(6,48), nn.GELU(),
            nn.Conv2d(48,4,3,padding=1), nn.PixelShuffle(2))
        self.cls = nn.Conv2d(128,69,1)

    def forward(self, x):
        z = self.down(x-.35*x.mean((2,3),keepdim=True))
        z = z+self.delta(z)
        return self.mask(z)[:,0].float(), self.cls(z).float()


def features(encoder, pixels):
    with autocast_context():
        layers = encoder._get_intermediate_layers_not_chunked(pixels.to(DEVICE),[3,7,11])
    z = torch.stack([F.layer_norm(t.float(), (768,)) for t in layers], 1)
    patches = z[:,:,5:].transpose(2,3).reshape(-1,2304,28,28)
    return patches.half(), z[:,:,0].half()


def geometry(mask, png):
    h,w = mask.shape
    x,y,u,v = png[:4]
    a,b = u-x,v-y
    return [np.log(a/w),np.log(b/h),np.log(mask.mean()),mask.sum()/(a*b),(u+x)/(2*w),(y+v)/(2*h)]


def descriptors(tokens, cls, hints):
    weights = F.avg_pool2d(hints[:,None],4).flatten(2).to(DEVICE)
    x = tokens.float().clamp(-3,3).flatten(2)
    fg = (x*weights).sum(2)/weights.sum(2).clamp_min(1e-6)
    ctx = x.mean(2)
    feat = torch.stack([fg,fg-ctx,ctx,cls.float().flatten(1)],1)
    return F.normalize(feat.view(-1,4,3,768),dim=-1)


def parts(z):
    return [F.normalize(t.flatten(1),dim=1) for t in (z[:,:2,:2],z[:,2,:2],z[:,1:,2:,1:])]


def kernels(a,b,shape_a,shape_b):
    def similarity(x,y):
        k = (x@y.T).clamp(-1,1)
        return .25*k+.50*k.square()+.25*k.pow(4)
    local,scene,ctx = [similarity(x,y) for x,y in zip(a,b,strict=True)]
    g = torch.exp(-torch.cdist(shape_a,shape_b).square()/6)
    return local, .50*scene+.30*ctx+.20*local, .45*local+.30*scene+.10*ctx+.15*g*local


@dataclass(frozen=True)
class Signals:
    candidates: tuple
    supplements: tuple = ()
    review: object = None


class SceneModels:
    def __init__(self, directory, fold, local):
        self.local = local
        self.encoder = local.encoder
        manifest = json.loads((Path(directory)/"scene.json").read_bytes())
        name = f"scene{fold}.pt"
        pack = verified(directory,name,manifest["heads"][name])
        self.net = SceneHead()
        self.net.load_state_dict(pack["dense"])
        self.net.eval().requires_grad_(False).to(DEVICE,memory_format=torch.channels_last)
        self.bank = [x.float().to(DEVICE) for x in pack["bank"]]
        self.coefs = [x.float().to(DEVICE) for x in pack["coefs"]]
        self.mean, self.scale, self.shape = [x.float().to(DEVICE) for x in pack["shape"]]
        self.transform = transforms.Compose([
            transforms.Resize((784,784)),transforms.ToTensor(),
            transforms.Normalize(manifest["mean"],manifest["std"])])

    def classify(self, desc, sizes):
        size = (torch.tensor(sizes,device=DEVICE,dtype=torch.float32)-self.mean)/self.scale
        matrices = kernels(parts(desc),self.bank,size,self.shape)
        return torch.stack([(k@w).argmax(1) for k,w in zip(matrices,self.coefs,strict=True)],1).tolist()

    def dense(self, images):
        """Use the calibrated batch width even at the end of a short stream."""
        if not 1 <= len(images) <= 12:
            raise ValueError("expected 1 to 12 frames")
        values = []
        pixels = torch.stack([self.transform(im) for im in images])
        for x in pixels.split(4):
            n = len(x)
            if n < 4:
                x = torch.cat([x,x[-1:].expand(4-n,-1,-1,-1)])
            with autocast_context():
                layers = self.encoder._get_intermediate_layers_not_chunked(x.to(DEVICE),[3,7,11])
            z = torch.stack([F.layer_norm(t[:,5:].float(),(768,)) for t in layers],1)
            z = whiten(z.transpose(2,3).reshape(-1,2304,49,49))
            values.append((18*z[:n]).round().clamp(-127,127).to(torch.int8))
        codes = torch.cat(values)
        x = (codes.to(FAST_DTYPE)/18).contiguous(memory_format=torch.channels_last)
        with autocast_context():
            m,c = self.net(x)
        return m.sigmoid().half().cpu(),c.softmax(1).half().cpu(),codes

    def _heads(self, z, pixels, hints):
        rgb = F.avg_pool2d(pixels,4).half().to(DEVICE).float()
        hint = F.avg_pool2d(hints[:,None].to(DEVICE),5,1,2)
        shared = whiten(z).to(FAST_DTYPE).contiguous(memory_format=torch.channels_last)
        outputs = []
        for kind in ("repair","contour","context"):
            with autocast_context():
                m,d,c,q = self.local.heads[kind](shared,rgb,hint)
            probs = classify(c,m if kind=="repair" else hint)
            values = [m[:,0].half()]
            if d is not None:
                values.append(d[:,0].half())
            values.append(probs)
            if q is not None:
                values.append(q.sigmoid())
            outputs.append([v.cpu().numpy() for v in values])
        return outputs

    def _encode(self, pixels):
        chunks = []
        for x in pixels.split(8):
            n = len(x)
            if n < 8:
                x = torch.cat([x,x[-1:].expand(8-n,-1,-1,-1)])
            chunks.append(tuple(v[:n] for v in features(self.encoder,x)))
        return tuple(torch.cat(group) for group in zip(*chunks,strict=True))

    def predict_regions(self, jobs, images, all_votes):
        """Only an agreed high-confidence replacement can consume a classification vote."""
        predictions, votes = [], []
        for start in range(0,len(jobs),8):
            chunk = jobs[start:start+8]
            pairs, masks, bounds = [], [], []
            for key,item in chunk:
                im = images[key]
                shape = im.height,im.width
                mask = decode(item.png,shape)
                rects = tuple(box(item.png,shape,s) for s in (2.25,3.75))
                pairs.extend(roi(im,mask,r,self.local.transform) for r in rects)
                masks.append(mask)
                bounds.append(rects)
            x,h = [torch.stack(ts) for ts in zip(*pairs,strict=True)]
            # A whole-image vote needs the same RGB embedding for every ROI
            # from this frame. Use a spare padding row when one is available.
            shared_full = None
            if len(x)%8 and len({key for key,_ in chunk})==1:
                frame = images[chunk[0][0]]
                whole_pixels = self.local.transform(frame.convert("RGB"))
                all_z,all_cls = self._encode(torch.cat([x,whole_pixels[None]]))
                shared_full = all_z[-1:],all_cls[-1:]
                z,cls = all_z[:-1],all_cls[:-1]
            else:
                z,cls = self._encode(x)
            outputs = self._heads(z,x,h)
            live = []
            for j,(_,item) in enumerate(chunk):
                pred = LocalPrediction(bounds[j],*(tuple(v[2*j:2*j+2] for v in values) for values in outputs))
                predictions.append(pred)
                votes.append(())
                probs = pred.repair[1]
                winner = int(probs.mean(0).argmax())
                if all_votes or (winner != item.label and probs.mean(0)[winner] > .65 and (probs.argmax(1)==winner).all()):
                    live.append(j)
            if not live:
                continue
            whole, sizes = [], []
            for i in live:
                key,item = chunk[i]
                im = images[key]
                whole.append(roi(im,masks[i],(0,0,im.width,im.height),self.local.transform))
                sizes.append(geometry(masks[i],item.png))
            pixels,hints = [torch.stack(ts) for ts in zip(*whole,strict=True)]
            features_full = (self._encode(pixels) if shared_full is None else
                             tuple(v.expand(len(live),*v.shape[1:]) for v in shared_full))
            full = descriptors(*features_full,hints)
            idx = [j for i in live for j in (2*i,2*i+1)]
            local = descriptors(z[idx],cls[idx],h[idx]).view(len(live),2,4,3,768)
            decisions = self.classify(torch.cat([local,full[:,None]],1),sizes)
            for i,v in zip(live,decisions,strict=True):
                votes[start+i] = tuple(v)
        return predictions,votes

    @torch.inference_mode()
    def predict(self, signals, read_image, *, all_votes=False, observe=None):
        keys = list(signals)
        prepared = {}
        for start in range(0,len(keys),12):
            block = keys[start:start+12]
            images = {k:read_image(k).convert("RGB") for k in block}
            m,c,codes = self.dense(list(images.values()))
            jobs = [(k,item) for k in block for item in signals[k].candidates]
            pred,votes = self.predict_regions(jobs,images,all_votes)
            offset = 0
            for j,k in enumerate(block):
                s = signals[k]
                end = offset+len(s.candidates)
                scene = Scene(images[k].size[::-1], m[j].float().numpy(), c[j].float().numpy(),
                              tuple(votes[offset:end]), s.supplements, s.review)
                if observe is not None:
                    observe(k,scene,codes[j])
                initial,tentative = prepare(scene,s.candidates,pred[offset:end])
                prepared[k] = scene,initial,tentative
                offset = end
        scores = _zoom(self.local,prepared,read_image)
        results = {}
        for key,(scene,initial,tentative) in prepared.items():
            picked,final = finish(scene,tentative,scores[key])
            results[key] = Result(initial,picked,final,scores[key])
        return results
