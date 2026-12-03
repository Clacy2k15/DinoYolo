# 把凍結的 D24 權重接到 Dinomaly2、YOLO 分割、ROI 分類和遮罩精修元件。
"""Load verified state dictionaries and reuse the D24 inference primitives."""

from pathlib import Path
import copy
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import stage1_model as stage1
from m2_d11_run import head_model, vectors
from m2_d16_model import RoiV2, routed_candidates
from m2_d19_model import build
from m2_d20_adapter import Foreground
from m2_d21_model import scored
from m2_d22b_eval import SceneV2
from m2_d22b_refiner import RefinerV2
from m2_d8_model import RoutedModel
import m2_d5_yolo as yolo


# 共用 DINOv3 編碼器提供特徵，再由異常閘門和產品頭分別產生分數與產品路由。
class Gate:
    def __init__(self, state, encoder_path, data, device, dtype, fusion, offsets):
        self.device, self.dtype = device, dtype
        self.cfg = dict(data["encoder"], weight=str(encoder_path))
        self.encoder, decoder = stage1.make_model(self.cfg, device)
        self.preprocess = stage1.Images(Path("."), [], self.cfg).transform
        self.names = dict(enumerate(data["products"]))
        self.A = self.install(decoder, state("A.pt"))
        self.B = self.install(copy.deepcopy(decoder), state("B.pt"))
        self.head = self.install(head_model(torch), state("head.pt"))
        self.p1 = self.install(nn.Linear(768, len(self.names)), state("p1.pt"))
        self.d5_head = self.install(nn.Linear(768, len(self.names)), state("d5_head.pt"))
        self.fusion, self.offsets = fusion, offsets
        self.B_scale = data["B_normalization"]

    def install(self, model, state):
        model.load_state_dict(state, strict=True)
        return model.to(self.device).eval().requires_grad_(False)

    def tokens(self, rgb):
        pixels = self.preprocess(Image.fromarray(rgb))[None].to(self.device)
        return stage1.encode(self.encoder, pixels, self.cfg, self.dtype)

    # FP16 模式下用 FP32 執行解碼器的注意力累加，避免異常圖溢位。
    def heat(self, model, features):
        # The decoder's linear attention accumulates over all tokens. These
        # reductions can overflow FP16 even when the encoded tokens are finite.
        use_half = self.dtype == torch.float16
        if use_half:
            features = features.float()
        with torch.autocast(self.device.type, dtype=self.dtype,
                            enabled=self.device.type == "cuda" and not use_half):
            en, de = model(features)
        return stage1.anomaly_maps(en, de, self.cfg)[0].cpu().numpy()

    def evaluate(self, tokens):
        heat = self.heat(self.A, tokens)
        top = np.partition(heat.ravel(), -2008)[-2008:].mean(dtype=np.float32)
        head = self.head(*vectors(tokens)).item()
        raw = self.fusion.decision_function(np.asarray([[top, head]], dtype=np.float32))[0]
        return float(np.float32(float(raw) + self.offsets.get(0, 0.))), heat


class Verifier:
    def __init__(self, head):
        self.head = head

    def predict(self, features, group=None):
        return self.head.predict_proba(features)[:, 1] if len(features) else np.empty(0)


class TimedScene(SceneV2):
    def __init__(self, runtime, *args):
        super().__init__(runtime, *args)
        self.measure_geometry = False
        self.pre_roi_at = None

    def roi_values(self, masks, boxes):
        if self.measure_geometry and self.pre_roi_at is None:
            self.pre_roi_at = self.models.clock()
        return super().roi_values(masks, boxes)


# 載入分類頭、三個 B0 分支、L1S 與 RefinerV2，保留權重包的設定和類別順序。
class FrozenRuntime:
    def __init__(self, directory, encoder_path, data, heads, offsets, device, bf16):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if bf16 and self.device.type == "cuda" else (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.settings = data["settings"]
        self.anchors, self.masks = data["anchors"], data["masks"]
        self.scales, self.visual = data["A_normalization"], heads["visual"]
        self.fit = {stem: Verifier(heads[f"{stem}_verifier"][0]) for stem in ("B1", "E2")}
        self.class_names = data["class_names"]

        def state(name):
            return torch.load(directory / name, map_location="cpu", weights_only=True)

        self.router = Gate(state, encoder_path, data, self.device, self.dtype, heads["fusion"][0], offsets)
        self.roi = RoiV2(self.router.encoder, self.router.cfg, data["roi"], tables=data["tables"])
        self.roi.models = heads["roi_v2"]
        self.roi.inference_dtype = self.dtype
        for product, table in enumerate(self.roi.tables):
            if len(table) > 1 and self.roi.models[product].classes_.tolist() != table:
                raise ValueError(f"ROIv2 class ordering differs for product {product}")

        self.members = {}
        for seed in (1, 2, 3):
            name = f"B0_Y{seed}"
            parent = build(dict(self.settings, yolo_seed=seed), self.device, None, classes=69,
                           initial=False, architecture=copy.deepcopy(data["architecture"]))
            parent.load_state_dict(state(name + ".pt"), strict=True)
            model = RoutedModel(yolo, dict(seed=seed), parent, tables=self.roi.tables,
                                adapter_width=data["adapter_width"])
            adapter = state(f"S_{seed}.pt")
            model.shared.load_state_dict(adapter["shared"], strict=True)
            if "private" in adapter:
                model.private.load_state_dict(adapter["private"], strict=True)
            model.shared.eval().requires_grad_(False)
            model.private.eval().requires_grad_(False)
            model.inference_dtype = self.dtype
            self.members[name] = model
        parent = build(dict(self.settings, yolo_seed=1), self.device, None, initial=False,
                       architecture=copy.deepcopy(data["architecture"]))
        parent.load_state_dict(state("L1.pt"), strict=True)
        foreground = Foreground(parent, self.settings)
        foreground.adapters.load_state_dict(state("S_L1.pt"), strict=True)
        foreground.inference_dtype = self.dtype
        self.members["L1S"] = foreground.eval().requires_grad_(False)
        self.refiner = RefinerV2(self.settings).to(self.device, memory_format=torch.channels_last)
        self.refiner.load_state_dict(state("refiner.pt"), strict=True)
        self.refiner.eval().requires_grad_(False)
        self.refiner.inference_dtype = self.dtype

    inference_mode = staticmethod(torch.inference_mode)
    score = staticmethod(scored)

    def clock(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def encode(self, rgb):
        return self.router.tokens(rgb)

    def gate(self, tokens):
        return self.router.evaluate(tokens)

    def route(self, features, flavor):
        head = self.router.d5_head if flavor == "d5" else self.router.p1
        return int(head(features[:, -1, 0].float()).argmax(1).item())

    def raw_heat(self, features):
        return self.router.heat(self.router.B, features).clip(min=0.)

    def normalize_heat(self, heat, product):
        return heat / (heat + np.float32(self.router.B_scale[self.router.names[product]]))

    def dense(self, name, value, product):
        model = self.members[name]
        return model.decode(value) if name == "L1S" else routed_candidates(model, value, product)

    # 將原始影像、特徵和熱圖交給單張影像的候選處理流程。
    def scene(self, rgb, tokens, heat, names):
        scene = TimedScene(self, np.ascontiguousarray(rgb[..., ::-1]), tokens, heat, self.scales, self.visual)
        if "L1S" in names:
            scene.anchor.route("d5")
        return scene
