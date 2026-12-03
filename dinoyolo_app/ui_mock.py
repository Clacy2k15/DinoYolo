# 檢查真實後端可用性，也提供可重現的模擬推論以驗證介面。
"""Backend bridge and standalone mock backend for the Dinoyolo Streamlit GUI.

Reuses Codex's ``schemas.py``, ``visualizer.py``, ``logger.py``, and ``pipeline.py``
directly whenever present, and bridges dynamically to ``engine.py`` once available.
When running in Demo / Mock mode (explicitly enabled via ``DINOYOLO_UI_MOCK=1`` or
the sidebar toggle), produces contract-identical ``InferenceResult`` and
``BatchRunSummary`` objects—reading real images/folders and saving real annotated
PNGs, masks, heatmaps, JSON, CSVs, and ``inference.log``—so the Streamlit frontend
can be verified independently of downloaded model weights.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from dinoyolo_app.fetch_weights import ENCODER

from dinoyolo_app.logger import timing_stats, write_logs
from dinoyolo_app.pipeline import discover_images
from dinoyolo_app.schemas import (
    BatchRunSummary,
    DefectItem,
    InferenceConfig,
    InferenceResult,
    TimingBreakdown,
)
from dinoyolo_app.visualizer import render_heatmap_overlay, render_result

GITHUB_REPO_URL = "https://github.com/Clacy2k15/DinoYolo"
DEFAULT_RELEASE_TAG = "weights-d24-v1"

ROUTES: tuple[str, ...] = ("E2_V2_Full", "B1_V2_Refiner", "E2_AB_Ref", "B1_AB_Ref")
POLICIES: tuple[str, ...] = ("max_class_f1", "d10_fp_cap")
STAGE1_CAPS: tuple[str, ...] = ("main", "0.005", "0.01", "0.02")
OVERLAY_MODES: tuple[str, ...] = ("both", "bbox", "mask")
ALL_FOLDS: tuple[int, ...] = (4, 1, 2, 3, 5)

MOCK_DEFECT_CATALOG: dict[str, list[tuple[int, str]]] = {
    "bottle": [(0, "broken_large"), (1, "broken_small"), (2, "contamination")],
    "cable": [(3, "bent_wire"), (5, "cut_inner_insulation"), (9, "poke_insulation")],
    "capsule": [(10, "crack"), (11, "faulty_imprint"), (13, "scratch")],
    "carpet": [(15, "color"), (16, "cut"), (17, "hole")],
    "grid": [(20, "bent"), (21, "broken"), (24, "thread")],
    "hazelnut": [(25, "crack"), (26, "cut"), (27, "hole")],
    "leather": [(29, "color"), (30, "cut"), (33, "poke")],
    "metal_nut": [(34, "bent"), (35, "color"), (37, "scratch")],
    "pill": [(38, "color"), (40, "contamination"), (41, "crack")],
    "screw": [(45, "manipulated_front"), (46, "scratch_head"), (49, "thread_top")],
    "tile": [(50, "crack"), (51, "glue_strip"), (53, "oil")],
    "toothbrush": [(55, "defective")],
    "transistor": [(56, "bent_lead"), (57, "cut_lead"), (58, "damaged_case")],
    "wood": [(60, "color"), (62, "hole"), (64, "scratch")],
    "zipper": [(65, "broken_teeth"), (66, "fabric_border"), (68, "split_teeth")],
}


def _try_import(module_name: str) -> Optional[Any]:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _scan_deploy_bundles(weights_dir: Path) -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    if not weights_dir.is_dir():
        return bundles
    for candidate in sorted(weights_dir.glob("F*")):
        manifest_path = candidate / "bundle_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            fold = int(manifest.get("fold", candidate.name.lstrip("F")))
            stage1 = manifest.get("stage1_thresholds") or {
                "main": float(manifest.get("gate_threshold", 0.48)),
                "0.005": float(manifest.get("gate_threshold", 0.48)) + 0.34,
                "0.01": float(manifest.get("gate_threshold", 0.48)) + 0.17,
                "0.02": float(manifest.get("gate_threshold", 0.48)),
            }
            bundles.append(
                {
                    "fold": fold,
                    "bundle_dir": str(candidate.resolve()),
                    "routes": list(manifest.get("routes", ROUTES)),
                    "policies": list(manifest.get("policies", POLICIES)),
                    "stage1_thresholds": {str(k): float(v) for k, v in stage1.items()},
                }
            )
        except Exception:
            continue
    return bundles


def get_safe_device_info(engine_mod: Optional[Any] = None) -> dict[str, Any]:
    if engine_mod is not None and hasattr(engine_mod, "get_device_info"):
        try:
            return dict(engine_mod.get_device_info())
        except Exception:
            pass
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": None,
        "bf16_supported": False,
        "cpu_name": platform.processor() or platform.machine() or "CPU",
    }
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


# 分開檢查後端匯入、可用折別、共用編碼器及裝置資訊。
def get_backend_status(weights_dir: str | Path = "weights/deploy") -> dict[str, Any]:
    """Inspect whether Codex's inference engine and GitHub Releases fold bundles are ready."""
    engine_mod = _try_import("dinoyolo_app.engine")
    pipeline_mod = _try_import("dinoyolo_app.pipeline")

    missing_modules: list[str] = []
    if engine_mod is None or not hasattr(engine_mod, "DinoyoloEngine"):
        missing_modules.append("dinoyolo_app.engine")
    if pipeline_mod is None or not hasattr(pipeline_mod, "run_batch"):
        missing_modules.append("dinoyolo_app.pipeline")

    weights_path = Path(weights_dir).expanduser().resolve()
    folds: list[dict[str, Any]] = []
    if engine_mod is not None and hasattr(engine_mod, "list_available_folds"):
        try:
            folds = list(engine_mod.list_available_folds(weights_path))
        except Exception:
            folds = _scan_deploy_bundles(weights_path)
    else:
        folds = _scan_deploy_bundles(weights_path)

    device_info = get_safe_device_info(engine_mod)
    return {
        "backend_ready": len(missing_modules) == 0,
        "missing_modules": missing_modules,
        "available_folds": folds,
        "weights_ready": bool(folds and (weights_path.parent / ENCODER).is_file()),
        "device_info": device_info,
        "engine_mod": engine_mod,
        "pipeline_mod": pipeline_mod,
    }


# 以固定規則產生測試用瑕疵與耗時欄位，供介面展示與測試。
class MockDinoyoloEngine:
    """Deterministic contract-compatible mock engine for standalone UI testing and demos."""

    def __init__(
        self,
        weights_dir: str | Path = "weights/deploy",
        fold: int = 4,
        device: str = "auto",
        warmup: bool = True,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.fold = int(fold)
        self.device = "cpu:mock" if device == "cpu" else "cuda:mock"
        self.warmup = warmup
        self._thresholds = {"main": 0.48, "0.005": 0.82, "0.01": 0.65, "0.02": 0.48}

    def get_operating_points(self) -> dict[str, Any]:
        return {
            "stage1_thresholds": dict(self._thresholds),
            "routes": list(ROUTES),
            "policies": list(POLICIES),
        }

    def close(self) -> None:
        return None

    def infer_image(
        self,
        image_source: str | Path | np.ndarray,
        config: InferenceConfig,
        *,
        relative_path: Optional[str] = None,
    ) -> tuple[InferenceResult, Optional[np.ndarray]]:
        t0 = time.perf_counter()
        if isinstance(image_source, np.ndarray):
            rgb = np.ascontiguousarray(image_source)
            img_path_str = relative_path or "uploaded_image.png"
        else:
            p = Path(image_source)
            with Image.open(p) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")))
            img_path_str = str(p)
        io_ms = (time.perf_counter() - t0) * 1000.0
        h, w = rgb.shape[:2]
        rel = relative_path or Path(img_path_str).name

        digest = int(hashlib.sha256(f"{rel}:{h}x{w}:F{config.fold}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(digest)

        path_lower = f"/{rel.replace(chr(92), '/').lower()}"
        full_lower = f"/{img_path_str.replace(chr(92), '/').lower()}"
        detected_product = next(
            (p for p in MOCK_DEFECT_CATALOG if f"/{p}/" in full_lower or f"/{p}/" in path_lower or p in path_lower),
            "metal_nut",
        )
        looks_good = (
            "/good/" in full_lower
            or "/good/" in path_lower
            or Path(rel).stem.lower().startswith("ok")
        )

        threshold = (
            float(config.stage1_threshold_override)
            if config.stage1_threshold_override is not None
            else float(self._thresholds.get(config.stage1_cap, 0.48))
        )
        gate_score = (
            float(rng.uniform(-1.2, threshold - 0.12))
            if looks_good
            else float(rng.uniform(threshold + 0.25, 3.8))
        )
        is_ng = gate_score >= threshold

        scale = 3.2 if self.device.startswith("cpu") else 1.0
        s1_enc = round(float(rng.uniform(22.0, 31.0)) * scale, 2)
        s1_gate = round(float(rng.uniform(11.0, 17.0)) * scale, 2)
        stage1_ms = round(s1_enc + s1_gate, 2)

        defects: list[DefectItem] = []
        yy, xx = np.mgrid[0:64, 0:64]
        anomaly_map = np.clip(rng.normal(0.12, 0.04, (64, 64)), 0.0, 1.0).astype(np.float32)

        if is_ng:
            is_e2 = config.route.startswith("E2")
            is_refined = config.route in ("E2_V2_Full", "B1_V2_Refiner")
            total_members = 4 if is_e2 else 3
            s2_route = round(float(rng.uniform(13.0, 19.0)) * scale, 2)
            s2_yolo = round(float(rng.uniform(95.0, 128.0) if is_e2 else rng.uniform(68.0, 92.0)) * scale, 2)
            s2_roi = round(float(rng.uniform(24.0, 38.0)) * scale, 2)
            s2_ref = round(float(rng.uniform(32.0, 52.0)) * scale, 2) if is_refined else 0.0
            s2_post = round(float(rng.uniform(8.0, 15.0)) * scale, 2)
            stage2_total = round(s2_route + s2_yolo + s2_roi + s2_ref + s2_post, 2)

            catalog = MOCK_DEFECT_CATALOG[detected_product]
            n_defects = int(rng.integers(1, min(3, len(catalog)) + 1))
            for idx in range(n_defects):
                cid, dtype = catalog[idx % len(catalog)]
                bw = int(rng.integers(max(28, w // 12), max(44, w // 4)))
                bh = int(rng.integers(max(28, h // 12), max(44, h // 4)))
                x1 = int(rng.integers(max(8, w // 10), max(16, w - bw - w // 10)))
                y1 = int(rng.integers(max(8, h // 10), max(16, h - bh - h // 10)))
                x2, y2 = min(w - 1, x1 + bw), min(h - 1, y1 + bh)

                my, mx = np.ogrid[0:h, 0:w]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                rx, ry = max(4.0, (x2 - x1) / 2.0), max(4.0, (y2 - y1) / 2.0)
                mask = (((mx - cx) / rx) ** 2 + ((my - cy) / ry) ** 2) <= 1.0
                area = int(mask.sum())

                gx, gy = cx / max(1, w) * 64.0, cy / max(1, h) * 64.0
                blob = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 4.5**2)))
                anomaly_map = np.maximum(anomaly_map, blob.astype(np.float32))

                defects.append(
                    DefectItem(
                        defect_id=idx + 1,
                        class_id=cid,
                        class_name=f"{detected_product}/{dtype}",
                        defect_type=dtype,
                        det_confidence=round(float(rng.uniform(0.68, 0.96)), 4),
                        cls_confidence=round(float(rng.uniform(0.74, 0.98)), 4),
                        votes=int(rng.integers(max(2, total_members - 1), total_members + 1)),
                        total_members=total_members,
                        bbox_xyxy=[x1, y1, x2, y2],
                        bbox_xywh=[x1, y1, x2 - x1, y2 - y1],
                        center_xy=[round(cx, 1), round(cy, 1)],
                        mask_area_px=area,
                        mask_area_ratio=round(area / float(max(1, h * w)), 6),
                        mask=mask,
                    )
                )
        else:
            s2_route = s2_yolo = s2_roi = s2_ref = s2_post = stage2_total = 0.0

        timings = TimingBreakdown(
            io_ms=round(io_ms, 2),
            s1_encoder_ms=s1_enc,
            s1_gate_ms=s1_gate,
            stage1_ms=stage1_ms,
            s2_route_heat_ms=s2_route,
            s2_yolo_cluster_ms=s2_yolo,
            s2_roi_verifier_ms=s2_roi,
            s2_refiner_v2_ms=s2_ref,
            s2_post_classify_ms=s2_post,
            stage2_total_ms=stage2_total,
            total_infer_ms=round(stage1_ms + stage2_total, 2),
            render_save_ms=0.0,
        )

        result = InferenceResult(
            image_path=img_path_str,
            relative_path=rel,
            image_size_hw=[h, w],
            verdict="NG" if is_ng else "OK",
            gate_score=round(gate_score, 4),
            gate_threshold=round(threshold, 4),
            stage1_cap=config.stage1_cap,
            predicted_product=detected_product if is_ng else None,
            defect_count=len(defects),
            defects=defects,
            r1_fallback_triggered=False,
            r1_fallback_rescued=False,
            timings=timings,
            fold=config.fold,
            route=config.route,
            policy=config.policy,
            device=self.device,
            timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        return result, anomaly_map


# 沿用正式輸出格式，讓前端測試可核對相對路徑、標註與日誌。
def run_mock_batch(
    engine: MockDinoyoloEngine,
    inputs: str | Path | list[Path],
    output_dir: Optional[str | Path],
    config: InferenceConfig,
    progress_callback: Optional[Callable[[int, int, InferenceResult], None]] = None,
    *,
    recursive: bool = False,
    exclude_dirs: tuple[str, ...] = ("ground_truth",),
) -> BatchRunSummary:
    """Run mock inference using Codex's exact visualizer, timing_stats, and write_logs."""
    if isinstance(inputs, list):
        paths = list(dict.fromkeys(Path(p).absolute() for p in inputs))
        root = Path(os.path.commonpath([str(p.parent) for p in paths])) if paths else Path.cwd()
    else:
        source = Path(inputs).expanduser().absolute()
        paths = discover_images(source, recursive=recursive, exclude_dirs=exclude_dirs)
        root = source.parent if source.is_file() else source

    output = Path(
        output_dir if output_dir is not None and str(output_dir).strip()
        else f"outputs/run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    ).resolve()
    paths = [
        p for p in paths
        if not any(p.resolve().is_relative_to(output / folder) for folder in ("annotated", "heatmaps", "masks", "logs"))
    ]
    if not paths:
        raise ValueError("No input images found")

    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (output / "annotated").mkdir(parents=True, exist_ok=True)

    results: list[InferenceResult] = []
    used_png: set[str] = set()

    for idx, path in enumerate(paths, start=1):
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = Path(path.name)

        t_io = time.perf_counter()
        try:
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")))
        except (OSError, ValueError) as exc:
            res = InferenceResult(
                image_path=str(path),
                relative_path=relative.as_posix(),
                image_size_hw=[0, 0],
                verdict="ERROR",
                gate_score=0.0,
                gate_threshold=0.0,
                stage1_cap=config.stage1_cap,
                predicted_product=None,
                defect_count=0,
                defects=[],
                r1_fallback_triggered=False,
                r1_fallback_rescued=False,
                timings=TimingBreakdown(io_ms=round((time.perf_counter() - t_io) * 1000.0, 2)),
                fold=config.fold,
                route=config.route,
                policy=config.policy,
                device=engine.device,
                timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                error=str(exc),
            )
        else:
            io_ms = (time.perf_counter() - t_io) * 1000.0
            res, heat = engine.infer_image(rgb, config, relative_path=relative.as_posix())
            res.image_path = str(path)
            res.timings.io_ms = round(res.timings.io_ms + io_ms, 2)

            target = relative
            suffix = 1
            while target.with_suffix(".png").as_posix().casefold() in used_png:
                suffix += 1
                target = relative.with_name(f"{relative.stem}_{suffix}{relative.suffix}")
            used_png.add(target.with_suffix(".png").as_posix().casefold())

            t_render = time.perf_counter()
            ann_path = output / "annotated" / target.with_suffix(".png")
            ann_path.parent.mkdir(parents=True, exist_ok=True)
            rendered = render_result(
                rgb,
                res,
                overlay_mode=config.overlay_mode,
                mask_alpha=config.mask_alpha,
                show_footer_coords=config.show_footer_coords,
            )
            Image.fromarray(rendered).save(ann_path)
            res.annotated_image_path = str(ann_path)

            if config.save_masks:
                for d in res.defects:
                    if d.mask is not None:
                        mask_path = output / "masks" / target.with_name(f"{target.stem}_defect_{d.defect_id}.png")
                        mask_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(d.mask.astype(np.uint8) * 255).save(mask_path)
                        res.mask_paths.append(str(mask_path))

            if config.save_heatmap and heat is not None:
                heat_path = output / "heatmaps" / target.with_suffix(".png")
                heat_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(render_heatmap_overlay(rgb, heat)).save(heat_path)
                res.heatmap_path = str(heat_path)

            res.timings.render_save_ms = round((time.perf_counter() - t_render) * 1000.0, 2)

        results.append(res)
        if progress_callback is not None:
            progress_callback(idx, len(paths), res)

    summary = BatchRunSummary(
        output_dir=str(output),
        total_images=len(results),
        ok_count=sum(r.verdict == "OK" for r in results),
        ng_count=sum(r.verdict == "NG" for r in results),
        error_count=sum(r.verdict == "ERROR" for r in results),
        total_defects=sum(r.defect_count for r in results),
        timing_stats=timing_stats(results),
        results=results,
        results_json_path=str(logs / "results.json"),
        summary_csv_path=str(logs / "summary.csv"),
        defects_csv_path=str(logs / "defects.csv"),
        log_path=str(logs / "inference.log"),
        config=config.to_dict(),
        hardware=get_safe_device_info(),
    )
    write_logs(summary)
    return summary
