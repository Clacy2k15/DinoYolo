# 離線推論引擎，負責權重驗證、裝置選擇，以及 D24 的兩階段判決。
"""Offline, batch-one inference using the frozen D24 decision paths."""

from datetime import datetime
import math
from pathlib import Path
import platform
import threading
import time
from typing import Optional

import numpy as np
from PIL import Image

from .fetch_weights import CAPS, ENCODER, read_json, sha256, verify_bundle
from .numeric_heads import load_heads, softmax
from .schemas import DefectItem, InferenceConfig, InferenceResult, TimingBreakdown


# 列出可選折別時只檢查權重包結構，完整雜湊等到載入模型時才核對。
def list_available_folds(weights_dir: str | Path = "weights/deploy") -> list[dict]:
    folds = []
    for fold in range(1, 6):
        directory = Path(weights_dir).expanduser().resolve() / f"F{fold}"
        try:
            card = verify_bundle(directory, fold, hashes=False)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        folds.append(dict(fold=fold, bundle_dir=str(directory), **{
            k: card[k] for k in ("routes", "policies", "stage1_thresholds")
        }))
    return folds


def get_device_info() -> dict:
    info = dict(cuda_available=False, gpu_name=None, vram_gb=None, bf16_supported=False,
                cpu_name=platform.processor() or platform.machine())
    try:
        import torch
    except ImportError:
        return info
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        with torch.cuda.device(0):
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        info.update(cuda_available=True, gpu_name=props.name,
                    vram_gb=props.total_memory / 1024 ** 3, bf16_supported=bf16)
    return info


class DinoyoloEngine:
    # 先驗證折別和共用編碼器，再選擇裝置、建立模型並視設定暖機。
    def __init__(self, weights_dir: str | Path = "weights/deploy", fold: int = 4,
                 device: str = "auto", warmup: bool = True):
        if fold not in range(1, 6) or device not in ("auto", "cuda", "cpu"):
            raise ValueError("Expected fold 1–5 and device auto, cuda or cpu")
        directory = Path(weights_dir).expanduser().resolve() / f"F{fold}"
        self._card = verify_bundle(directory, fold)
        encoder = directory.parent.parent / ENCODER
        if sha256(encoder) != self._card["encoder_sha256"]:
            raise ValueError("DINOv3 encoder SHA-256 mismatch")
        self.fold = fold
        self._device_mode = device
        self._lock = threading.RLock()
        info = get_device_info()
        if device == "cuda" and not info["cuda_available"]:
            raise RuntimeError("CUDA requested, but PyTorch cannot access a CUDA device")
        self.device = "cuda" if device != "cpu" and info["cuda_available"] else "cpu"
        from .model_runtime import FrozenRuntime

        heads, offsets = load_heads(directory)
        self._runtime = FrozenRuntime(directory, encoder, read_json(directory / "runtime.json"),
                                      heads, offsets, self.device, info["bf16_supported"])
        if warmup:
            try:
                self._infer(np.full((160, 160, 3), 114, dtype=np.uint8),
                            InferenceConfig(fold=fold, device=device, warmup=False), "<warmup>",
                            "<warmup>", force_ng=True)
            except Exception:
                self.close()
                raise

    def get_operating_points(self) -> dict:
        return dict(stage1_thresholds=dict(self._card["stage1_thresholds"]),
                    routes=list(self._card["routes"]), policies=list(self._card["policies"]))

    # 鎖定同一個引擎的推論入口，避免推論與關閉模型同時操作。
    def infer_image(self, image_source: str | Path | np.ndarray, config: InferenceConfig, *,
                    relative_path: Optional[str] = None) -> tuple[InferenceResult, Optional[np.ndarray]]:
        with self._lock:
            if self._runtime is None:
                raise RuntimeError("Inference engine is closed")
            return self._infer(image_source, config, relative_path, None)

    # 先用選定操作點做影像級 OK／NG 判決，NG 才進入第二階段。
    def _infer(self, source, config, relative, name, *, force_ng=False):
        rt = self._runtime
        if config.fold != self.fold or config.device not in ("auto", self.device):
            raise ValueError("Configuration fold or device differs from the loaded engine")
        if (config.route not in self._card["routes"] or config.policy not in self._card["policies"]
                or config.stage1_cap not in CAPS):
            raise ValueError("Unknown route, policy or Stage 1 operating point")
        threshold = float(self._card["stage1_thresholds"][config.stage1_cap]
                          if config.stage1_threshold_override is None else config.stage1_threshold_override)
        if not math.isfinite(threshold):
            raise ValueError("Stage 1 threshold must be finite")
        path = "<array>" if isinstance(source, np.ndarray) else str(Path(source).expanduser().absolute())
        result = InferenceResult(
            name or path, relative or (Path(path).name if path != "<array>" else path),
            [0, 0], "ERROR", 0., threshold, config.stage1_cap, None, 0, [], False, False,
            TimingBreakdown(), self.fold, config.route, config.policy, self.device,
            datetime.now().astimezone().isoformat(),
        )
        timings = result.timings
        start = time.perf_counter()
        try:
            if isinstance(source, np.ndarray):
                if source.ndim != 3 or source.shape[2] != 3 or not source.size or source.dtype != np.uint8:
                    raise ValueError("Expected a non-empty RGB uint8 array of shape (H, W, 3)")
                rgb = np.ascontiguousarray(source)
            else:
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            timings.io_ms = (time.perf_counter() - start) * 1000
            result.error = str(exc)
            return result, None
        timings.io_ms = (time.perf_counter() - start) * 1000
        result.image_size_hw = list(rgb.shape[:2])
        with rt.inference_mode():
            t = rt.clock()
            tokens = rt.encode(rgb)
            end = rt.clock()
            timings.s1_encoder_ms = (end - t) * 1000
            result.gate_score, heat = rt.gate(tokens)
            if not math.isfinite(result.gate_score):
                raise RuntimeError("Stage 1 produced a non-finite gate score")
            split = rt.clock()
            timings.s1_gate_ms = (split - end) * 1000
            timings.stage1_ms = timings.s1_encoder_ms + timings.s1_gate_ms
            result.verdict = "NG" if force_ng or result.gate_score >= threshold else "OK"
            if result.verdict == "NG":
                result.defects = self._stage2(rt, rgb, tokens, heat, config, result)
                result.defect_count = len(result.defects)
        timings.total_infer_ms = timings.stage1_ms + timings.stage2_total_ms
        return result, heat

    # 使用 B1 或 E2 的凍結操作點合併候選，精修路線再更新遮罩並套用保護規則。
    @staticmethod
    def _stage2(rt, rgb, tokens, heat, config, result):
        timings = result.timings
        stem = config.route[:2]
        point = rt.anchors[stem][config.policy]
        names = rt.settings["routes"][f"{stem}_Ref"]
        t = rt.clock()
        scene = rt.scene(rgb, tokens, heat, names)
        result.predicted_product = rt.router.names[scene.product]
        routed = rt.clock()
        timings.s2_route_heat_ms = (routed - t) * 1000
        scene.groups(names, point)
        clustered = rt.clock()
        scene.measure_geometry = True
        base, trace = rt.score(scene, names, point, rt.fit[stem])
        verified = rt.clock()
        geometries = scene.pre_roi_at or clustered
        timings.s2_yolo_cluster_ms = (geometries - routed) * 1000
        timings.s2_roi_verifier_ms = (verified - geometries) * 1000
        result.r1_fallback_triggered = trace["triggered"]
        result.r1_fallback_rescued = trace["rescued"]
        pred = base
        refined = verified
        if config.route in ("E2_V2_Full", "B1_V2_Refiner"):
            option = rt.masks[stem][config.policy]
            refined_masks = scene.masks_v2(rt.refiner, base, point, names, option)
            refined = rt.clock()
            timings.s2_refiner_v2_ms = (refined - verified) * 1000
            pred = scene.protect(base, refined_masks, point, option["cls_mode"], option["post_iom"])
        defects = _defects(scene, pred, point["beta"], rt.class_names, len(names))
        finished = rt.clock()
        timings.s2_post_classify_ms = (finished - refined) * 1000
        timings.stage2_total_ms = (finished - t) * 1000
        return defects

    def close(self) -> None:
        with self._lock:
            runtime, self._runtime = self._runtime, None
            if runtime is not None:
                del runtime
                if self.device == "cuda":
                    import torch
                    torch.cuda.empty_cache()


# 結合 YOLO 與 ROI 分類機率，將瑕疵框、遮罩面積及投票數整理成輸出欄位。
def _defects(scene, pred, beta, names, total_members):
    if not len(pred["scores"]):
        return []
    labels, = scene.labels(pred, [beta])
    yolo = pred["class_probs"]
    roi = pred["roi"]
    logits = (1 - beta) * np.log(yolo.clip(1e-12, 1.)) + beta * np.log(roi.clip(1e-12, 1.))
    probs = np.where(yolo.sum(1, keepdims=True) > 0., softmax(logits), roi)
    class_column = {int(label): column for column, label in enumerate(scene.table)}
    defects = []
    masks = pred["masks"].cpu().numpy()
    for index, (label, score, box, votes, mask) in enumerate(zip(
        labels, pred["scores"], pred["boxes"], pred["votes"], masks, strict=True
    )):
        x1, y1, x2, y2 = map(int, box)
        label = int(label)
        name = names[label]
        area = int(mask.sum())
        defects.append(DefectItem(
            index + 1, label, name, name.split("/", 1)[-1], float(np.clip(score, 0, 1)),
            float(probs[index, class_column[label]]), int(votes), total_members, [x1, y1, x2, y2],
            [x1, y1, x2 - x1, y2 - y1], [(x1 + x2) / 2, (y1 + y2) / 2], area, area / mask.size, mask,
        ))
    return defects
