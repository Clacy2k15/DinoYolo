# Streamlit 桌面入口，讓使用者設定模型、提交影像及瀏覽檢測成果。
"""Streamlit Web GUI for Dinoyolo industrial defect detection (Stage 1 + Stage 2)."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from PIL import Image
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinoyolo_app import fetch_weights
from dinoyolo_app.pipeline import discover_images
from dinoyolo_app.schemas import BatchRunSummary, InferenceConfig, InferenceResult
from dinoyolo_app.ui_components import (
    inject_custom_css,
    render_image_inspector,
    render_outputs_and_logs,
    render_summary_metrics,
    render_timing_breakdown,
)
from dinoyolo_app.ui_mock import (
    ALL_FOLDS,
    OVERLAY_MODES,
    POLICIES,
    ROUTES,
    STAGE1_CAPS,
    MockDinoyoloEngine,
    get_backend_status,
    run_mock_batch,
)


def _clean_user_path(raw: str) -> str:
    """Trim whitespace and surrounding quotes copied from Windows Explorer."""
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def _resolve_output_dir(custom_output: str) -> Path:
    cleaned = _clean_user_path(custom_output)
    if cleaned:
        return Path(cleaned)
    return REPO_ROOT / "outputs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _safe_discover_images(target: Path, recursive: bool, exclude_ground_truth: bool) -> list[Path]:
    exclude_dirs = ("ground_truth",) if exclude_ground_truth else ()
    try:
        return list(discover_images(target, recursive=recursive, exclude_dirs=exclude_dirs))
    except (FileNotFoundError, OSError):
        return []


# 將目前的引擎保存在工作階段，讓同一設定的後續操作可重用模型。
@st.cache_resource
def _engine_holder() -> dict[str, Any]:
    """Process-wide single-slot holder so switching folds releases previous GPU VRAM."""
    return {"key": None, "engine": None}


def _release_cached_engine() -> None:
    holder = _engine_holder()
    old = holder.get("engine")
    if old is not None and hasattr(old, "close"):
        try:
            old.close()
        except Exception:
            pass
    holder["engine"] = None
    holder["key"] = None


def _schedule_process_shutdown(delay_seconds: float = 0.6) -> None:
    """Terminate the Streamlit server cleanly after flushing the shutdown UI message."""
    def _exit_soon() -> None:
        time.sleep(max(0.0, delay_seconds))
        os._exit(0)

    threading.Thread(target=_exit_soon, name="dinoyolo-shutdown", daemon=True).start()


def _trigger_full_shutdown() -> None:
    _release_cached_engine()
    st.session_state["dy_shutdown_requested"] = True
    _schedule_process_shutdown(0.6)


def _trigger_vram_only() -> None:
    _release_cached_engine()
    st.session_state["dy_vram_released_notice"] = True


# 區分完整停止 Streamlit 與僅釋放模型的操作。
@st.dialog("關閉系統確認")
def _shutdown_dialog() -> None:
    st.write("請選擇關閉方式：")
    st.markdown(
        "- **關閉所有服務並結束程式**：釋放 GPU 記憶體並乾淨結束 Streamlit 背景伺服器與命令提示字元視窗。\n"
        "- **僅釋放 GPU 記憶體（保留背景服務）**：釋放模型 VRAM，背景伺服器維持待命，直接關閉此分頁即可。"
    )
    c1, c2 = st.columns(2)
    if c1.button(
        "關閉所有服務並結束程式",
        type="primary",
        width="stretch",
        key="btn_shutdown_all",
        on_click=_trigger_full_shutdown,
    ):
        st.rerun()
    if c2.button(
        "僅釋放 GPU（保留服務）",
        width="stretch",
        key="btn_shutdown_vram_only",
        on_click=_trigger_vram_only,
    ):
        st.rerun()
    if st.button("取消", width="stretch", key="btn_shutdown_cancel"):
        st.rerun()


# 折別、裝置或暖機設定等載入條件改變時，先釋放舊引擎再建立新引擎。
def _load_cached_engine(
    weights_dir: str,
    fold: int,
    device: str,
    warmup: bool,
    use_mock: bool,
) -> Any:
    holder = _engine_holder()
    key = (weights_dir, int(fold), device, bool(warmup), bool(use_mock))
    if holder.get("key") == key and holder.get("engine") is not None:
        return holder["engine"]

    _release_cached_engine()
    with st.spinner(f"正在載入 Dinoyolo F{fold} 雙階段模型權重（{device}）..."):
        if use_mock:
            engine = MockDinoyoloEngine(weights_dir=weights_dir, fold=fold, device=device, warmup=warmup)
        else:
            status = get_backend_status(weights_dir)
            engine_mod = status["engine_mod"]
            if engine_mod is None or not hasattr(engine_mod, "DinoyoloEngine"):
                raise RuntimeError("尚未找到後端推論模組 dinoyolo_app.engine，請先完成後端安裝或切換至模擬模式。")
            engine = engine_mod.DinoyoloEngine(weights_dir=weights_dir, fold=fold, device=device, warmup=warmup)
    holder["key"] = key
    holder["engine"] = engine
    return engine


# 以同一個批次流程處理各種輸入，將檢測進度與輸出位置回傳給介面。
def _execute_batch(
    *,
    inputs: Path | list[Path],
    output_dir: Path,
    config: InferenceConfig,
    weights_dir: str,
    use_mock: bool,
    pipeline_mod: Optional[Any],
    recursive: bool = False,
    exclude_ground_truth: bool = True,
) -> BatchRunSummary:
    engine = _load_cached_engine(weights_dir, config.fold, config.device, config.warmup, use_mock)
    exclude_dirs = ("ground_truth",) if exclude_ground_truth else ()

    progress_bar = st.progress(0.0, text="準備執行推論...")
    status_slot = st.empty()

    def on_progress(done: int, total: int, res: InferenceResult) -> None:
        ratio = done / max(1, total)
        t = res.timings
        progress_bar.progress(
            min(1.0, ratio),
            text=f"進度 {done}/{total} ｜ [{res.verdict}] {res.relative_path} ｜ "
            f"S1 {t.stage1_ms:.1f}ms + S2 {t.stage2_total_ms:.1f}ms = {t.total_infer_ms:.1f}ms",
        )
        status_slot.caption(
            f"最新完成：{res.relative_path} → **{res.verdict}**（瑕疵 {res.defect_count}，總耗時 {t.total_infer_ms:.1f} ms）"
        )

    try:
        if use_mock:
            summary = run_mock_batch(
                engine,
                inputs,
                output_dir,
                config,
                progress_callback=on_progress,
                recursive=recursive,
                exclude_dirs=exclude_dirs,
            )
        else:
            if pipeline_mod is None or not hasattr(pipeline_mod, "run_batch"):
                raise RuntimeError("找不到 dinoyolo_app.pipeline.run_batch。")
            summary = pipeline_mod.run_batch(
                engine,
                inputs,
                output_dir,
                config,
                progress_callback=on_progress,
                recursive=recursive,
                exclude_dirs=exclude_dirs,
            )
    finally:
        progress_bar.empty()
        status_slot.empty()

    return summary


def _find_local_mvtec_samples() -> list[str]:
    root = REPO_ROOT / "datasets" / "mvtec_ad"
    if not root.is_dir():
        return []
    samples: list[str] = []
    for product in ("bottle", "metal_nut", "hazelnut", "cable", "capsule"):
        test_dir = root / product / "test"
        if not test_dir.is_dir():
            continue
        for sub in sorted(test_dir.iterdir()):
            if not sub.is_dir():
                continue
            imgs = sorted(sub.glob("*.png"))
            if imgs:
                samples.append(str(imgs[0]))
                if len(samples) >= 8:
                    return samples
    return samples


# 列出部署目錄缺少的折別，下載並驗證後重新載入側欄選項。
def _render_fold_download(weights_dir: str, installed_folds: list[dict[str, Any]]) -> None:
    missing_folds = sorted(set(ALL_FOLDS) - {int(bundle["fold"]) for bundle in installed_folds})
    if not missing_folds:
        return

    with st.expander("下載折別"):
        selected = st.multiselect(
            "選擇要下載的折別", missing_folds,
            format_func=lambda fold: f"F{fold}", key="dy_download_folds",
        )
        if st.button("下載選取的折別", key="btn_download_folds", disabled=not selected):
            deploy = Path(weights_dir).expanduser().resolve()
            try:
                with st.spinner("正在從 GitHub 下載並驗證權重。每折約 820 MiB，請保持視窗開啟。"):
                    fetch_weights.fetch(deploy.parent, selected, fetch_weights.REPO, fetch_weights.TAG, deploy=deploy)
            except Exception as exc:
                st.error(f"權重下載失敗：{exc}")
            else:
                st.session_state["dy_downloaded_notice"] = "、".join(f"F{fold}" for fold in selected)
                st.rerun()


# 集中處理側欄設定、三種影像輸入方式和共用的結果面板。
def main() -> None:
    st.set_page_config(
        page_title="Dinoyolo 工業瑕疵檢測介面",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    if st.session_state.get("dy_shutdown_requested"):
        st.title("Dinoyolo 雙階段瑕疵檢測系統")
        st.success(
            "所有背景服務已安全關閉，GPU 記憶體已釋放。\n\n"
            "您現在可以直接關閉此瀏覽器分頁；黑色命令提示字元視窗亦會自動結束。"
        )
        return

    if st.session_state.pop("dy_vram_released_notice", False):
        st.toast("已釋放模型與 GPU 記憶體，背景服務維持待命（您可直接關閉分頁或繼續檢測）。")
    if downloaded := st.session_state.pop("dy_downloaded_notice", ""):
        st.toast(f"{downloaded} 已下載並驗證，可以在模型折別中選用。")

    st.markdown(
        """
        <div class="dy-page-header">
            <div>
                <h1 class="dy-page-title">Dinoyolo 雙階段瑕疵檢測系統</h1>
                <div class="dy-page-sub">
                    Stage 1 影像級異常閘門（DINOv3 + Dinomaly2 Arm A + G1 Fusion）→
                    Stage 2 像素級定位、共識遮罩精修 v2 與細分類（YOLO26-Seg + ROIv2 + 12D Verifier + RefinerV2）
                </div>
            </div>
            <div><span class="dy-pill">D24 Frozen Pipeline</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    env_mock_default = os.environ.get("DINOYOLO_UI_MOCK", "").strip().lower() in ("1", "true", "yes")

    # ---------------- Sidebar Configuration ----------------
    with st.sidebar:
        st.markdown(
            """
            <div class="dy-brand">
                <span class="dy-brand-title">DINOYOLO</span>
                <span class="dy-brand-tag">D24 GUI</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.subheader("模型與輸出設定")
        default_weights = str(REPO_ROOT / "weights" / "deploy")
        weights_dir = st.text_input(
            "權重部署目錄",
            value=default_weights,
            help="包含 F1–F5 純數值凍結權重包（bundle_manifest.json）之目錄，由 GitHub Releases 下載。",
        )
        weights_dir_clean = _clean_user_path(weights_dir) or default_weights
        status = get_backend_status(weights_dir_clean)
        real_ready = bool(status["backend_ready"] and status["weights_ready"])
        if status["backend_ready"]:
            _render_fold_download(weights_dir_clean, status["available_folds"] if real_ready else [])

        use_mock = st.toggle(
            "前端展示模擬模式 (Mock)",
            value=(env_mock_default or not real_ready),
            help="後端或權重尚未就緒時可開啟此模式預覽完整介面與輸出格式；正式推論請關閉。",
        )

        dev_info = status["device_info"]
        if dev_info.get("cuda_available"):
            vram_txt = f"{float(dev_info['vram_gb']):.1f} GB" if dev_info.get("vram_gb") is not None else "CUDA"
            st.success(f"偵測到 GPU：{dev_info['gpu_name']}（{vram_txt}）")
        else:
            st.info(f"運算裝置：CPU（{dev_info.get('cpu_name', 'CPU')}）")

        if use_mock:
            fold_options = list(ALL_FOLDS)
            fold_thresholds = {
                f: {"main": 0.48, "0.005": 0.82, "0.01": 0.65, "0.02": 0.48} for f in fold_options
            }
        else:
            bundles = status["available_folds"]
            fold_options = [int(b["fold"]) for b in bundles] or [4]
            if 4 in fold_options:
                fold_options = [4] + [f for f in fold_options if f != 4]
            fold_thresholds = {int(b["fold"]): b.get("stage1_thresholds", {}) for b in bundles}

        fold_labels = {
            1: "F1（D24 中位數折 · 68.44% Cls F1）",
            2: "F2（D24 最高分類 · 69.41% Cls F1）",
            3: "F3（D24 驗證折 · 68.00% Cls F1）",
            4: "F4（預設推薦 · 75.35% Loc F1 / 最低誤報）",
            5: "F5（D24 驗證折 · 67.30% Cls F1）",
        }
        selected_fold = st.selectbox(
            "模型折別 (Fold F1–F5)",
            options=fold_options,
            index=0,
            format_func=lambda f: fold_labels.get(f, f"F{f}"),
        )

        route_labels = {
            "E2_V2_Full": "E2_V2_Full（推薦 · 4 YOLO + RefinerV2 + SymTTA）",
            "B1_V2_Refiner": "B1_V2_Refiner（高速 · 3 YOLO + RefinerV2）",
            "E2_AB_Ref": "E2_AB_Ref（4 YOLO 無精修基準）",
            "B1_AB_Ref": "B1_AB_Ref（3 YOLO 無精修基準）",
        }
        selected_route = st.selectbox(
            "推論路線 (Route)",
            options=list(ROUTES),
            index=0,
            format_func=lambda r: route_labels.get(r, r),
        )

        selected_policy = st.selectbox(
            "Stage 2 操作策略",
            options=list(POLICIES),
            index=0,
            format_func=lambda p: (
                "max_class_f1（預設 · 最大類別 F1）" if p == "max_class_f1" else "d10_fp_cap（低誤報操作點）"
            ),
        )

        thr_map = fold_thresholds.get(selected_fold, {})
        cap_labels = {
            "main": f"main（最大 NG F1 · thr={thr_map.get('main', 0.48):.3f}）",
            "0.005": f"0.5% OK FPR 上限（thr={thr_map.get('0.005', 0.82):.3f}）",
            "0.01": f"1.0% OK FPR 上限（thr={thr_map.get('0.01', 0.65):.3f}）",
            "0.02": f"2.0% OK FPR 上限（thr={thr_map.get('0.02', 0.48):.3f}）",
        }
        selected_cap = st.selectbox(
            "Stage 1 OK/NG 操作點",
            options=list(STAGE1_CAPS),
            index=0,
            format_func=lambda c: cap_labels.get(c, c),
        )

        use_custom_thr = st.checkbox("自訂覆寫 Stage 1 門檻", value=False)
        custom_thr: Optional[float] = None
        if use_custom_thr:
            default_thr = float(thr_map.get(selected_cap, 0.48))
            custom_thr = float(
                st.number_input(
                    "自訂 Stage 1 門檻值",
                    value=default_thr,
                    step=0.05,
                    format="%.4f",
                )
            )

        device_choice = st.selectbox(
            "推論運算裝置",
            options=["auto", "cuda", "cpu"],
            index=0,
            format_func=lambda d: {"auto": "自動選擇 (優先 CUDA)", "cuda": "強制 CUDA GPU", "cpu": "強制 CPU"}.get(d, d),
        )
        do_warmup = st.checkbox("首次載入執行 GPU 暖機", value=True)

        st.divider()
        st.subheader("標註與輸出設定")
        overlay_labels = {
            "both": "邊界框 + 分割遮罩（推薦）",
            "bbox": "僅邊界框 (Bounding Box)",
            "mask": "僅分割遮罩 (Segmentation Mask)",
        }
        overlay_mode = st.selectbox(
            "瑕疵標示方式",
            options=list(OVERLAY_MODES),
            index=0,
            format_func=lambda m: overlay_labels.get(m, m),
        )
        mask_alpha = st.slider("分割遮罩透明度", min_value=0.10, max_value=0.85, value=0.38, step=0.02)
        show_footer_coords = st.checkbox("於輸出影像底部附瑕疵座標摘要", value=True)
        save_masks = st.checkbox("另存各瑕疵二值遮罩 (masks/)", value=False)
        save_heatmap = st.checkbox("另存 Stage 1 異常熱圖疊圖", value=False)
        custom_output = st.text_input(
            "輸出資料夾路徑（留空自動建立）",
            value="",
            placeholder="預設 outputs/run_YYYYMMDD_HHMMSS",
        )

        if st.button("釋放已快取模型記憶體", width="stretch"):
            _release_cached_engine()
            st.toast("已釋放模型與 GPU 記憶體，下次推論將重新載入。")

        st.divider()
        if st.button("⏻ 關閉系統", width="stretch", key="btn_open_shutdown"):
            _shutdown_dialog()

    if use_mock:
        st.markdown(
            """
            <div class="dy-mock-banner">
                <b>目前為前端展示模擬模式 (Mock Mode)</b>：用於介面操作、標註格式、推論時間拆解與 Log 匯出展示。
                權重準備完成後，可於左側關閉「前端展示模擬模式」執行真實模型推論。
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not real_ready:
        missing_txt = "、".join(status["missing_modules"]) if status["missing_modules"] else "無"
        st.error(
            f"尚未偵測到完整的後端模組或凍結權重（缺少模組：{missing_txt}；可用折別數：{len(status['available_folds'])}）。\n\n"
            "在 Windows 可雙擊 `run_gui.bat` 自動準備環境和預設權重；也可在側欄用「下載折別」準備模型。\n\n"
            f"若需先檢視介面，可於左側邊欄開啟「前端展示模擬模式 (Mock)」。"
        )

    config = InferenceConfig(
        fold=int(selected_fold),
        route=selected_route,  # type: ignore[arg-type]
        policy=selected_policy,  # type: ignore[arg-type]
        stage1_cap=selected_cap,  # type: ignore[arg-type]
        stage1_threshold_override=custom_thr,
        overlay_mode=overlay_mode,  # type: ignore[arg-type]
        mask_alpha=float(mask_alpha),
        show_footer_coords=bool(show_footer_coords),
        save_masks=bool(save_masks),
        save_heatmap=bool(save_heatmap),
        device=device_choice,  # type: ignore[arg-type]
        warmup=bool(do_warmup),
    )

    can_run = use_mock or real_ready

    # ---------------- Input Source Tabs ----------------
    tab_file, tab_folder, tab_upload = st.tabs(
        ["單張影像路徑", "資料夾批次檢測（含 MVTec-AD）", "拖拉上傳影像"]
    )

    with tab_file:
        local_samples = _find_local_mvtec_samples()
        if local_samples:
            scol1, scol2 = st.columns([3, 1])
            picked_sample = scol1.selectbox(
                "快速帶入本機 MVTec-AD 範例圖片（選用）",
                options=["（手動輸入路徑）", *local_samples],
                index=0,
            )
            if scol2.button("帶入路徑", width="stretch", disabled=picked_sample == "（手動輸入路徑）"):
                st.session_state["dy_single_path"] = picked_sample

        single_path_raw = st.text_input(
            "輸入本機影像路徑",
            key="dy_single_path",
            placeholder=r"例如：C:\images\example.png",
        )
        single_path = Path(_clean_user_path(single_path_raw)) if single_path_raw.strip() else None

        if single_path is not None:
            if single_path.is_file():
                try:
                    with Image.open(single_path) as im:
                        w, h = im.size
                        st.caption(f"已確認影像：{single_path}（{w} × {h}）")
                except Exception as exc:
                    st.warning(f"檔案無法以影像開啟：{exc}")
            else:
                st.warning(f"找不到檔案：{single_path}")

        if st.button(
            "開始檢測單張影像",
            type="primary",
            disabled=(not can_run) or (single_path is None) or (not single_path.is_file()),
            key="btn_run_single",
        ):
            assert single_path is not None
            out_dir = _resolve_output_dir(custom_output)
            try:
                summary = _execute_batch(
                    inputs=single_path,
                    output_dir=out_dir,
                    config=config,
                    weights_dir=weights_dir_clean,
                    use_mock=use_mock,
                    pipeline_mod=status["pipeline_mod"],
                )
                st.session_state["dy_last_summary"] = summary
                st.session_state["dy_inspector_idx"] = 0
                st.success(f"檢測完成！已自動輸出至：{summary.output_dir}")
            except Exception as exc:
                st.error(f"檢測執行失敗：{exc}")

    with tab_folder:
        folder_raw = st.text_input(
            "輸入本機資料夾路徑（支援任意影像目錄或 MVTec-AD 產品／test 目錄）",
            key="dy_folder_path",
            placeholder=r"例如：C:\images\bottle\test",
        )
        opt_col1, opt_col2 = st.columns(2)
        recursive = opt_col1.checkbox("遞迴掃描子資料夾（Recursive）", value=True, key="dy_recursive")
        exclude_gt = opt_col2.checkbox(
            "排除 ground_truth 遮罩資料夾（MVTec-AD 建議開啟）",
            value=True,
            key="dy_exclude_gt",
        )

        folder_path = Path(_clean_user_path(folder_raw)) if folder_raw.strip() else None
        discovered: list[Path] = []
        if folder_path is not None:
            if folder_path.is_dir():
                discovered = _safe_discover_images(folder_path, recursive, exclude_gt)
                st.info(f"掃描到 **{len(discovered)}** 張影像（保留相對子路徑輸出，避免同名檔案互相覆蓋）。")
                if discovered:
                    preview_rel = [p.relative_to(folder_path).as_posix() for p in discovered[:8]]
                    more = f"\n... 其餘 {len(discovered) - 8} 張" if len(discovered) > 8 else ""
                    st.code("\n".join(preview_rel) + more, language="text")
            else:
                st.warning(f"找不到資料夾：{folder_path}")

        if st.button(
            f"開始批次檢測（{len(discovered)} 張）" if discovered else "開始批次檢測",
            type="primary",
            disabled=(not can_run) or (folder_path is None) or (len(discovered) == 0),
            key="btn_run_folder",
        ):
            assert folder_path is not None
            out_dir = _resolve_output_dir(custom_output)
            try:
                summary = _execute_batch(
                    inputs=folder_path,
                    output_dir=out_dir,
                    config=config,
                    weights_dir=weights_dir_clean,
                    use_mock=use_mock,
                    pipeline_mod=status["pipeline_mod"],
                    recursive=recursive,
                    exclude_ground_truth=exclude_gt,
                )
                st.session_state["dy_last_summary"] = summary
                st.session_state["dy_inspector_idx"] = 0
                st.success(
                    f"批次檢測完成（共 {summary.total_images} 張：OK {summary.ok_count} / NG {summary.ng_count}），"
                    f"已輸出至：{summary.output_dir}"
                )
            except Exception as exc:
                st.error(f"批次檢測執行失敗：{exc}")

    with tab_upload:
        uploaded_files = st.file_uploader(
            "拖拉或選取單張／多張待測影像",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            accept_multiple_files=True,
            key="dy_uploaded_files",
        )
        if uploaded_files:
            st.caption(f"已選取 {len(uploaded_files)} 張待測影像。")

        if st.button(
            f"開始檢測上傳影像（{len(uploaded_files)} 張）" if uploaded_files else "開始檢測上傳影像",
            type="primary",
            disabled=(not can_run) or (not uploaded_files),
            key="btn_run_upload",
        ):
            out_dir = _resolve_output_dir(custom_output)
            upload_dir = out_dir / "uploaded_inputs"
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_paths: list[Path] = []
            seen_names: dict[str, int] = {}
            for uf in uploaded_files:
                base_name = Path(uf.name).name
                count = seen_names.get(base_name, 0)
                seen_names[base_name] = count + 1
                final_name = base_name if count == 0 else f"{Path(base_name).stem}_{count}{Path(base_name).suffix}"
                dest = upload_dir / final_name
                dest.write_bytes(uf.getvalue())
                saved_paths.append(dest)
            try:
                summary = _execute_batch(
                    inputs=saved_paths,
                    output_dir=out_dir,
                    config=config,
                    weights_dir=weights_dir_clean,
                    use_mock=use_mock,
                    pipeline_mod=status["pipeline_mod"],
                )
                st.session_state["dy_last_summary"] = summary
                st.session_state["dy_inspector_idx"] = 0
                st.success(f"上傳影像檢測完成！已自動輸出至：{summary.output_dir}")
            except Exception as exc:
                st.error(f"上傳影像檢測失敗：{exc}")

    # ---------------- Results Display ----------------
    summary_obj: Optional[BatchRunSummary] = st.session_state.get("dy_last_summary")
    if summary_obj is not None:
        st.divider()
        render_summary_metrics(summary_obj)

        res_tab1, res_tab2, res_tab3 = st.tabs(
            ["檢測影像與瑕疵明細", "推論速度拆解（Stage 1 + Stage 2）", "自動輸出與 Log 紀錄"]
        )
        with res_tab1:
            render_image_inspector(summary_obj)
        with res_tab2:
            render_timing_breakdown(summary_obj)
        with res_tab3:
            render_outputs_and_logs(summary_obj)


if __name__ == "__main__":
    main()
