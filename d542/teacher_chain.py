"""Resident single-caller R1 candidate pipeline. No per-image results persist across calls."""
from dataclasses import dataclass
import torch
from dinoyolo_candidates.bundle import load_models
from .teacher_middle import Inputs, TeacherMiddle, TileViews
from .scene import SceneModels
from .teacher_review import ReviewStage


class SharedTiles(TileViews):
    def fields(self,images,tokens,main):
        for peak,fields in super().fields(images,tokens,main):
            self.tiles.append(fields[1:])
            yield peak,fields


class SharedScene(SceneModels):
    def dense(self,images):
        m,c,self.codes = super().dense(images)
        return m,c,self.codes


@dataclass(frozen=True)
class RegionResult:
    items: list
    proposals: list


class TeacherChain(TeacherMiddle):
    """From ordered upstream anchors and shared Stage 1 tokens to the D240 boundary."""
    def __init__(self,root,fold,gate):
        self.gate = gate
        self.views = SharedTiles(root,fold,gate)
        self.views.tiles = []
        self.scene = SharedScene(root,fold,load_models(gate.encoder,fold))
        self.scene.codes = None
        self.review = ReviewStage(root,fold,self)

    @torch.inference_mode()
    def process(self,images,anchors,scores,tokens,*,observe=None):
        if self.views.tiles or self.scene.codes is not None:
            raise RuntimeError("One caller per engine required")
        try:
            signals = self.views.predict_many(images,anchors,scores,tokens)
            inputs = [Inputs(tuple(c),tuple(p),active) for _,c,p,active in signals]
            middle = self.finish_many(images,inputs)
            current = [v.final for v in middle]
            if observe is not None:
                observe(current)
            margins = [s-self.gate.threshold for s in scores]
            selected,pools = self.review.predict(images,current,margins,self.views.tiles,self.scene.codes)
            return [RegionResult(v,p) for v,p in zip(selected,pools,strict=True)]
        finally:
            self.views.tiles.clear()
            self.scene.codes = None

    def from_anchors(self,image,anchors,score,tokens):
        return self.process([image],[anchors],[score],[tokens])[0]
