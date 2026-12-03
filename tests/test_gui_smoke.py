# 透過 Streamlit AppTest 核對輸入、下載、結果檢視與關閉流程。
"""Automated frontend smoke & contract tests for the Dinoyolo Streamlit GUI."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinoyolo_app.schemas import InferenceConfig
from dinoyolo_app.ui_mock import (
    ALL_FOLDS,
    OVERLAY_MODES,
    ROUTES,
    MockDinoyoloEngine,
    get_backend_status,
    run_mock_batch,
)


# 建立含同名影像與 ground_truth 的測試目錄，以驗證掃描與輸出規則。
def _make_mvtec_like_tree(root: Path) -> Path:
    """Create a synthetic MVTec-AD product folder with colliding 000.png names and ground_truth."""
    product_dir = root / "bottle"
    for rel in (
        "test/good/000.png",
        "test/broken_large/000.png",
        "test/contamination/000.png",
        "ground_truth/broken_large/000_mask.png",
    ):
        p = product_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((160, 160, 3), 120, dtype=np.uint8)
        Image.fromarray(arr).save(p)
    return product_dir


class TestFrontendContractAndMockPipeline(unittest.TestCase):
    def test_mvtec_nested_folder_batch_and_logs(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            product_dir = _make_mvtec_like_tree(tmp_path)
            out_dir = tmp_path / "out_batch"

            engine = MockDinoyoloEngine(fold=4, device="auto")
            cfg = InferenceConfig(
                fold=4,
                route="E2_V2_Full",
                overlay_mode="both",
                save_masks=True,
                save_heatmap=True,
            )
            progress_events: list[tuple[int, int, str]] = []
            summary = run_mock_batch(
                engine,
                product_dir,
                out_dir,
                cfg,
                progress_callback=lambda i, n, r: progress_events.append((i, n, r.verdict)),
                recursive=True,
                exclude_dirs=("ground_truth",),
            )

            # ground_truth must be excluded -> exactly 3 test images
            self.assertEqual(summary.total_images, 3)
            self.assertEqual(len(progress_events), 3)
            self.assertEqual(summary.error_count, 0)
            self.assertEqual(summary.ok_count, 1)
            self.assertEqual(summary.ng_count, 2)
            self.assertGreater(summary.total_defects, 0)

            # Verify colliding 000.png files were preserved under distinct relative subfolders
            ann_paths = [Path(r.annotated_image_path) for r in summary.results if r.annotated_image_path]
            self.assertEqual(len(set(ann_paths)), 3)
            for p in ann_paths:
                self.assertTrue(p.is_file(), f"Missing annotated image: {p}")

            # Verify OK early exit vs NG Stage 2 five sub-stages
            ok_res = next(r for r in summary.results if r.verdict == "OK")
            self.assertEqual(ok_res.timings.stage2_total_ms, 0.0)
            self.assertEqual(ok_res.defect_count, 0)

            ng_res = next(r for r in summary.results if r.verdict == "NG")
            self.assertGreater(ng_res.timings.stage1_ms, 0.0)
            self.assertGreater(ng_res.timings.s2_route_heat_ms, 0.0)
            self.assertGreater(ng_res.timings.s2_yolo_cluster_ms, 0.0)
            self.assertGreater(ng_res.timings.s2_roi_verifier_ms, 0.0)
            self.assertGreater(ng_res.timings.s2_refiner_v2_ms, 0.0)
            self.assertGreater(ng_res.timings.s2_post_classify_ms, 0.0)
            self.assertTrue(ng_res.heatmap_path and Path(ng_res.heatmap_path).is_file())
            self.assertTrue(len(ng_res.mask_paths) == ng_res.defect_count)

            # Verify Codex logger outputs exist and match schema
            self.assertTrue(Path(summary.results_json_path).is_file())
            self.assertTrue(Path(summary.summary_csv_path).is_file())
            self.assertTrue(Path(summary.defects_csv_path).is_file())
            self.assertTrue(Path(summary.log_path).is_file())

            payload = json.loads(Path(summary.results_json_path).read_text(encoding="utf-8"))
            self.assertEqual(payload["total_images"], 3)
            self.assertIn("s2_refiner_v2_ms", payload["timing_stats"])
            self.assertIn("mean", payload["timing_stats"]["stage1_ms"])

            with Path(summary.defects_csv_path).open(encoding="utf-8-sig") as f:
                defect_rows = list(csv.DictReader(f))
            self.assertEqual(len(defect_rows), summary.total_defects)

    def test_all_folds_routes_and_overlay_modes(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img = tmp_path / "metal_nut" / "test" / "scratch" / "001.png"
            img.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((128, 128, 3), 100, dtype=np.uint8)).save(img)

            for fold in ALL_FOLDS:
                engine = MockDinoyoloEngine(fold=fold, device="cpu")
                res, _ = engine.infer_image(img, InferenceConfig(fold=fold, route="E2_V2_Full", device="cpu"))
                self.assertEqual(res.fold, fold)
                self.assertEqual(res.verdict, "NG")

            engine = MockDinoyoloEngine(fold=4)
            for route in ROUTES:
                res, _ = engine.infer_image(img, InferenceConfig(fold=4, route=route))  # type: ignore[arg-type]
                if route in ("E2_AB_Ref", "B1_AB_Ref"):
                    self.assertEqual(res.timings.s2_refiner_v2_ms, 0.0)
                else:
                    self.assertGreater(res.timings.s2_refiner_v2_ms, 0.0)

            for mode in OVERLAY_MODES:
                out_dir = tmp_path / f"out_{mode}"
                summary = run_mock_batch(engine, img, out_dir, InferenceConfig(fold=4, overlay_mode=mode))  # type: ignore[arg-type]
                ann = Path(summary.results[0].annotated_image_path or "")
                self.assertTrue(ann.is_file())

    def test_backend_status_reports_gracefully(self) -> None:
        status = get_backend_status("weights/deploy")
        self.assertIn("backend_ready", status)
        self.assertIn("device_info", status)


class TestStreamlitAppSmoke(unittest.TestCase):
    # 模擬下載完成後，確認新折別出現在推論選單。
    def test_downloaded_fold_becomes_selectable(self) -> None:
        import tempfile
        from unittest.mock import patch

        from streamlit.testing.v1 import AppTest

        from dinoyolo_app.fetch_weights import ENCODER, REPO, TAG

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DINOYOLO_UI_MOCK": "0"}):
            weights = Path(tmp)
            deploy = weights / "bundles"
            (weights / ENCODER).write_bytes(b"test encoder")
            installed = {4}

            def list_folds(directory):
                return [{"fold": fold} for fold in sorted(installed)] if directory == deploy else []

            def install_folds(_weights, folds, _repo, _tag, *, deploy):
                installed.update(folds)

            with (
                patch("dinoyolo_app.engine.list_available_folds", side_effect=list_folds),
                patch("dinoyolo_app.fetch_weights.fetch", side_effect=install_folds) as fetch,
            ):
                app = AppTest.from_file(str(REPO_ROOT / "dinoyolo_app" / "gui.py"), default_timeout=20)
                app.run().sidebar.text_input[0].set_value(str(deploy)).run()
                downloads = app.multiselect(key="dy_download_folds")
                self.assertEqual(downloads.options, ["F1", "F2", "F3", "F5"])

                downloads.select(2).run()
                app.button(key="btn_download_folds").click().run()
                self.assertFalse(app.exception)
                fetch.assert_called_once_with(weights, [2], REPO, TAG, deploy=deploy)
                self.assertEqual(app.multiselect(key="dy_download_folds").options, ["F1", "F3", "F5"])
                fold = next(widget for widget in app.selectbox if widget.label.startswith("模型折別"))
                fold.select(2).run()
                self.assertEqual(fold.value, 2)
                self.assertFalse(app.exception)

    def test_streamlit_apptest_single_and_folder_mock_flow(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as exc:
            self.skipTest(f"streamlit not installed in current test interpreter: {exc}")

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            product_dir = _make_mvtec_like_tree(tmp_path)
            single_img = product_dir / "test" / "broken_large" / "000.png"
            out_dir = tmp_path / "gui_out"

            prev_env = os.environ.get("DINOYOLO_UI_MOCK")
            os.environ["DINOYOLO_UI_MOCK"] = "1"
            try:
                at = AppTest.from_file(str(REPO_ROOT / "dinoyolo_app" / "gui.py"), default_timeout=20)
                at.run()
                self.assertEqual(len(at.exception), 0, f"Initial render failed: {at.exception}")

                # Set custom output directory in sidebar
                at.sidebar.text_input[1].set_value(str(out_dir))
                # Run single image path in tab 1
                at.text_input(key="dy_single_path").set_value(f'"{single_img}"')
                at.run()
                self.assertEqual(len(at.exception), 0, f"Single path input failed: {at.exception}")

                at.button(key="btn_run_single").click().run()
                self.assertEqual(len(at.exception), 0, f"Single inference click failed: {at.exception}")
                self.assertTrue((out_dir / "logs" / "results.json").is_file())

                # Run folder batch in tab 2 (with ground_truth excluded)
                out_folder = tmp_path / "gui_out_folder"
                at.sidebar.text_input[1].set_value(str(out_folder))
                at.text_input(key="dy_folder_path").set_value(str(product_dir))
                at.run()
                at.button(key="btn_run_folder").click().run()
                self.assertEqual(len(at.exception), 0, f"Folder batch click failed: {at.exception}")

                payload = json.loads((out_folder / "logs" / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(payload["total_images"], 3)
                self.assertEqual(payload["ok_count"], 1)
                self.assertEqual(payload["ng_count"], 2)
            finally:
                if prev_env is None:
                    os.environ.pop("DINOYOLO_UI_MOCK", None)
                else:
                    os.environ["DINOYOLO_UI_MOCK"] = prev_env

    # 模擬下拉選單、下一張、上一張和重新檢測，核對影像索引。
    def test_uploaded_image_inspector_keeps_selection_on_rerun(self) -> None:
        import tempfile
        from unittest.mock import patch

        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DINOYOLO_UI_MOCK": "1"}):
            root = Path(tmp)
            sample = _make_mvtec_like_tree(root) / "test" / "good" / "000.png"
            app = AppTest.from_file(str(REPO_ROOT / "dinoyolo_app" / "gui.py"), default_timeout=20).run()
            app.sidebar.text_input[1].set_value(str(root / "output"))
            uploader = app.file_uploader(key="dy_uploaded_files")
            sample_bytes = sample.read_bytes()
            for index in range(3):
                uploader.upload(f"upload_{index}.png", sample_bytes, mime_type="image/png")
            app.run()
            app.button(key="btn_run_upload").click().run()

            def selector():
                self.assertFalse(app.exception)
                return next(widget for widget in app.selectbox if widget.label == "選擇檢視影像")

            select_id = selector().id
            self.assertEqual(selector().value, 0)
            selector().select_index(1).run()
            self.assertEqual(selector().value, 1)
            app.run()
            self.assertEqual(selector().id, select_id)
            self.assertEqual(selector().value, 1)
            selector().select_index(2).run()
            self.assertEqual(selector().value, 2)
            self.assertTrue(any("upload_2.png</div>" in item.value for item in app.markdown))

            next(button for button in app.button if button.label == "下一張 ➡").click().run()
            self.assertEqual(selector().value, 0)
            self.assertEqual(selector().id, select_id)
            next(button for button in app.button if button.label == "⬅ 上一張").click().run()
            self.assertEqual(selector().value, 2)

            app.button(key="btn_run_upload").click().run()
            self.assertEqual(selector().value, 0)

    # 分別確認釋放 GPU 和停止服務的狀態變化。
    def test_streamlit_shutdown_dialog_options(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as exc:
            self.skipTest(f"streamlit not installed in current test interpreter: {exc}")

        from unittest.mock import patch

        prev_env = os.environ.get("DINOYOLO_UI_MOCK")
        os.environ["DINOYOLO_UI_MOCK"] = "1"
        try:
            at = AppTest.from_file(str(REPO_ROOT / "dinoyolo_app" / "gui.py"), default_timeout=20)
            at.run()
            self.assertEqual(len(at.exception), 0, f"Initial render failed: {at.exception}")

            # Open shutdown dialog and choose VRAM-only release (keeps server alive)
            at.button(key="btn_open_shutdown").click().run()
            self.assertEqual(len(at.exception), 0, f"Open shutdown dialog failed: {at.exception}")
            at.button(key="btn_shutdown_vram_only").click().run()
            self.assertEqual(len(at.exception), 0, f"VRAM-only shutdown option failed: {at.exception}")
            self.assertFalse(bool(at.session_state["dy_shutdown_requested"] if "dy_shutdown_requested" in at.session_state else False))

            # Open shutdown dialog again and choose full shutdown (mock os._exit so test runner stays alive)
            with patch("os._exit") as mock_exit:
                at.button(key="btn_open_shutdown").click().run()
                self.assertEqual(len(at.exception), 0)
                at.button(key="btn_shutdown_all").click().run()
                self.assertEqual(len(at.exception), 0, f"Full shutdown option failed: {at.exception}")
                self.assertTrue(at.session_state["dy_shutdown_requested"])
                self.assertTrue(any("所有背景服務已安全關閉" in s.value for s in at.success))
                # Wait briefly for the 0.6s daemon timer to fire the mocked os._exit(0)
                import time

                deadline = time.monotonic() + 2.5
                while not mock_exit.called and time.monotonic() < deadline:
                    time.sleep(0.05)
                mock_exit.assert_called_once_with(0)
        finally:
            if prev_env is None:
                os.environ.pop("DINOYOLO_UI_MOCK", None)
            else:
                os.environ["DINOYOLO_UI_MOCK"] = prev_env


if __name__ == "__main__":
    unittest.main()
