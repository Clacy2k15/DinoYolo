"""One resident inference pipeline, with no access to split tables or prior outputs."""
from dataclasses import asdict
from pathlib import Path
import torch
from device import FAST_DTYPE
from .gate import Gate, route, load_encoder
from .detector import Detector
from .anchors import Anchors
from .window_search import WindowSearch
from .teacher_chain import TeacherChain
from .teacher_tail import TeacherTail


class Engine:
    def __init__(self, root, fold=1):
        root = Path(root)
        self.fold = fold
        encoder = load_encoder(root)
        # All encoder projections already run in BF16 under autocast. Cast the
        # frozen weights once, preserving FP32 layer norms and residuals.
        for layer in encoder.modules():
            if isinstance(layer,(torch.nn.Linear,torch.nn.Conv2d)):
                layer.to(FAST_DTYPE)
        self.gate = Gate(root, fold, encoder)
        self.detector = Detector(root, fold, encoder)
        self.chain = TeacherChain(root, fold, self.gate)
        self.anchors = Anchors(root, fold, self.chain.views)
        self.windows = WindowSearch(root, fold)
        self.tail = TeacherTail(root, fold, self.chain)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.tail.close()

    @torch.inference_mode()
    def predict(self, image, *, folds=None, observe=None, on_heat=None, mark=None):
        if image.mode != "RGB":
            image = image.convert("RGB")
        score,tokens,heat = self.gate.classify(image, mark=mark)
        if mark:
            mark("anomaly")
        decision = route(score,self.gate.threshold,lambda:self.gate.rescue(tokens))
        if on_heat is not None:
            on_heat(heat)
        if observe:
            observe("gate", [])
        plan = (self.fold,)*4 if folds is None else tuple(folds)
        result = dict(model="D542",folds=list(plan),decision=asdict(decision),items=[])
        if decision.forward:
            raw,extra = None,None
            if decision.stage1_ng:
                raw,scene,base = self.detector.detect_scene(image,tokens,heat)
                if mark:
                    mark("detector")
                extra = self.windows.predict(scene,base,raw[0],score)
                del scene,base
                if mark:
                    mark("windows")
            if observe:
                observe("detector", [] if raw is None else raw[0])
                observe("windows", [] if extra is None else [extra])

            def source(field):
                anchors = self.anchors.build(image,raw,field,extra) if raw is not None else []
                if observe:
                    observe("anchors", anchors)
                return anchors

            region = self.chain.from_anchors(image,source,score,tokens)
            if mark:
                mark("regions")
            if observe:
                observe("regions", region.items)
            _,_,final = self.tail.predict(image,region,score-self.gate.threshold,plan,mark=mark)
            confs = self.tail.last_confidences
            result["items"] = [dict(label=v.label,name=self.detector.labels[v.label],
                                    confidence=round(float(c),4),png=list(v.png))
                               for v,c in zip(final,confs,strict=True)]
        result["has_instances"] = bool(result["items"])
        return result
