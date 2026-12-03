# 檢查推論資料契約及凍結權重可用時的後端整合流程。
"""Contract tests and optional integration checks with the frozen weight bundles."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import os
import time

import numpy as np
from PIL import Image
import pytest

from dinoyolo_app.engine import DinoyoloEngine, get_device_info, list_available_folds
from dinoyolo_app.fetch_weights import POLICIES, ROUTES, extract_bundle, verify_bundle
from dinoyolo_app.pipeline import discover_images, run_batch
from dinoyolo_app.schemas import DefectItem, InferenceConfig


# 以可控的測試模型模擬兩階段的輸出，讓基本測試可獨立執行。
class TestRuntime:
    __test__ = False
    inference_mode = staticmethod(nullcontext)
    clock = staticmethod(time.perf_counter)
    settings = {"routes": {"B1_Ref": [1, 2, 3], "E2_Ref": [1, 2, 3, 4]}}
    anchors = {stem: {policy: {"beta": .5} for policy in POLICIES} for stem in ("B1", "E2")}
    masks = {stem: {policy: {"cls_mode": "avg", "post_iom": "none"} for policy in POLICIES}
             for stem in ("B1", "E2")}
    fit = {"B1": None, "E2": None}
    refiner = None
    class_names = ["bottle/broken_large"]
    router = SimpleNamespace(names={0: "bottle"})

    def encode(self, rgb):
        return rgb

    def gate(self, rgb):
        return float(rgb[0, 0, 0] > 0), np.eye(6)

    def scene(self, rgb, tokens, heat, names):
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[6:12, 2:8] = True
        prediction = {
            "scores": np.array([.8]), "boxes": np.array([[2, 6, 8, 12]]), "votes": np.array([3]),
            "masks": SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: mask[None])),
            "roi": np.array([[1.]]), "class_probs": np.array([[1.]]),
        }
        return SimpleNamespace(product=0, table=[0], pre_roi_at=None, groups=lambda *_: None,
                               prediction=prediction, labels=lambda *_: [np.array([0])],
                               masks_v2=lambda *_: mask[None], protect=lambda base, *_: base)

    def score(self, scene, names, point, fit):
        scene.pre_roi_at = self.clock()
        return scene.prediction, dict(triggered=True, rescued=True)


@pytest.fixture
def engine():
    import threading

    result = DinoyoloEngine.__new__(DinoyoloEngine)
    result.fold, result.device = 4, "cpu"
    result._lock = threading.RLock()
    result._runtime = TestRuntime()
    result._card = dict(routes=ROUTES, policies=POLICIES,
                        stage1_thresholds={"main": .5, "0.005": .6, "0.01": .4, "0.02": .3})
    return result


# 分別核對 OK 提早結束及 NG 進入 Stage 2 的耗時欄位。
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("policy", POLICIES)
def test_routing_and_timing(engine, route, policy):
    config = InferenceConfig(route=route, policy=policy, device="cpu")
    rgb = np.zeros((20, 24, 3), dtype=np.uint8)
    ok, _ = engine.infer_image(rgb, config)
    assert ok.verdict == "OK"
    assert ok.timings.stage2_total_ms == 0
    assert ok.timings.total_infer_ms == ok.timings.stage1_ms
    rgb[0, 0, 0] = 1
    ng, _ = engine.infer_image(rgb, config)
    assert ng.verdict == "NG" and ng.predicted_product == "bottle"
    assert ng.r1_fallback_triggered and ng.r1_fallback_rescued
    assert ng.defects[0].mask_area_px == 36
    assert ng.defects[0].bbox_xywh == [2, 6, 6, 6]
    assert ng.defects[0].total_members == (4 if route.startswith("E2") else 3)
    assert ng.timings.stage2_total_ms == pytest.approx(sum(
        v for k, v in ng.timings.to_dict().items() if k.startswith("s2_")
    ))
    assert (ng.timings.s2_refiner_v2_ms > 0.) == ("_V2_" in route)
    assert "mask" not in ng.defects[0].to_dict()


def test_batch_nested_outputs(engine, tmp_path):
    root = tmp_path / "產品"
    for folder, value in (("good", 0), ("broken", 255), ("ground_truth", 255)):
        (root / folder).mkdir(parents=True)
        Image.new("RGB", (80, 40), (value, 0, 0)).save(root / folder / "000.png")
    (root / "broken" / "001.png").write_text("not an image")
    assert len(discover_images(root, True)) == 3
    progress = []
    cfg = InferenceConfig(save_masks=True, save_heatmap=True)
    summary = run_batch(engine, root, tmp_path / "output", cfg,
                        lambda i, n, r: progress.append((i, n, r.verdict)), recursive=True)
    assert (summary.ok_count, summary.ng_count, summary.error_count, summary.total_defects) == (1, 1, 1, 1)
    assert [p[:2] for p in progress] == [(1, 3), (2, 3), (3, 3)]
    output = Path(summary.output_dir)
    assert (output / "annotated/good/000.png").is_file()
    assert (output / "annotated/broken/000.png").is_file()
    assert (output / "masks/broken/000_defect_1.png").is_file()
    assert (output / "heatmaps/good/000.png").is_file()
    result = json.loads(Path(summary.results_json_path).read_text(encoding="utf-8"))
    assert result["results"][0]["defects"][0]["mask_area_px"] == 36
    for name, size in ((summary.summary_csv_path, 3), (summary.defects_csv_path, 1)):
        with Path(name).open(encoding="utf-8-sig", newline="") as stream:
            assert len(list(csv.DictReader(stream))) == size
    assert "ERROR 1" in Path(summary.log_path).read_text(encoding="utf-8")


# 驗證權重包不接受預期清單以外的 ZIP 項目。
def test_archive_rejects_unexpected_entries(tmp_path):
    import zipfile

    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../unexpected", "unexpected")
    with pytest.raises(ValueError, match="unexpected|Unexpected"):
        extract_bundle(path, tmp_path)


def test_real_bundles():
    weights = Path(os.environ.get("DINOYOLO_TEST_WEIGHTS", "weights/deploy"))
    if os.environ.get("DINOYOLO_TEST_IMAGE") is None or not list_available_folds(weights):
        pytest.skip("Ready bundles and a Development image are required")
    asset = Path(os.environ["DINOYOLO_TEST_IMAGE"])
    devices = ["cuda", "cpu"] if get_device_info()["cuda_available"] else ["cpu"]
    for card in list_available_folds(weights):
        fold = card["fold"]
        manifest = verify_bundle(Path(card["bundle_dir"]), fold)
        receipt = manifest["head_verification"]
        assert receipt["max_abs_diff"] < 1e-6 and receipt["decision_agreement"] == 1.
        for device in devices:
            engine = DinoyoloEngine(weights, fold, device, warmup=False)
            try:
                for route in ROUTES:
                    cfg = InferenceConfig(fold=fold, route=route, device=device, stage1_threshold_override=-1e10)
                    result, heat = engine.infer_image(asset, cfg)
                    assert result.verdict == "NG" and result.device == device and result.predicted_product
                    assert heat.shape == (448, 448)
                    assert result.timings.stage2_total_ms > 0
            finally:
                engine.close()


# 在支援的 CUDA 環境檢查 FP16 路徑的異常分數維持有限值。
def test_cuda_fp16_fallback(monkeypatch):
    from dinoyolo_app import engine as engine_module

    weights = Path(os.environ.get("DINOYOLO_TEST_WEIGHTS", "weights/deploy"))
    source = os.environ.get("DINOYOLO_TEST_IMAGE")
    hardware = get_device_info()
    if not source or not hardware["cuda_available"] or 4 not in {b["fold"] for b in list_available_folds(weights)}:
        pytest.skip("F4, CUDA and a Development image are required")
    monkeypatch.setattr(engine_module, "get_device_info", lambda: dict(hardware, bf16_supported=False))
    fallback = DinoyoloEngine(weights, 4, warmup=False)
    try:
        import torch

        assert fallback._runtime.dtype == torch.float16
        cfg = InferenceConfig(stage1_threshold_override=-1e10)
        result, heat = fallback.infer_image(source, cfg)
        assert result.verdict == "NG" and result.device == "cuda"
        assert np.isfinite(result.gate_score) and np.isfinite(heat).all()
        assert result.timings.stage2_total_ms > 0.
    finally:
        fallback.close()
