# Streamlit 的顯示元件與樣式，負責統計卡、耗時圖和影像檢視。
"""Modular Streamlit UI components for the Dinoyolo defect inspection app.

Styled with a crisp light analytics palette inspired by modern minimalist dashboards:
- Canvas: #F9F9FB
- Surface cards & sidebar: #FFFFFF with #EFF0F6 borders and soft diffused shadows
- Primary accent: #1B59F8 (royal blue) with #EEF4FF ice-blue highlights
- Semantic accents: mint-emerald (#2FEA9B -> #16A34A) for OK, warm coral-red (#FF8A3D -> #F43F5E) for NG
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

try:
    import altair as alt

    HAS_ALTAIR = True
except Exception:
    alt = None  # type: ignore[assignment]
    HAS_ALTAIR = False

from dinoyolo_app.schemas import BatchRunSummary, InferenceResult

# Cohesive royal-blue + warm-coral + mint palette aligned with the light analytics theme
STAGE_SPECS: list[tuple[str, str, str, str]] = [
    ("s1_encoder_ms", "S1.1 DINOv3 Encoder", "Stage 1", "#1B59F8"),
    ("s1_gate_ms", "S1.2 Arm A + Head + G1 Gate", "Stage 1", "#6C9BFF"),
    ("s2_route_heat_ms", "S2.1 產品路由與 B-Heat", "Stage 2", "#FF9F43"),
    ("s2_yolo_cluster_ms", "S2.2 YOLO26-Seg 與 WBF 聚類", "Stage 2", "#FF5C77"),
    ("s2_roi_verifier_ms", "S2.3 ROIv2 與 12 維物理驗證器", "Stage 2", "#8B5CF6"),
    ("s2_refiner_v2_ms", "S2.4 共識感知遮罩精修 v2", "Stage 2", "#EC4899"),
    ("s2_post_classify_ms", "S2.5 後段保護與最終分類融合", "Stage 2", "#22C55E"),
]


def _field_stat(summary: BatchRunSummary, field_name: str, metric: str) -> float:
    """Read per-field latency stat from Codex's timing_stats schema with safe fallback."""
    stats = summary.timing_stats or {}
    entry = stats.get(field_name)
    if isinstance(entry, dict) and metric in entry:
        return float(entry[metric])

    valid = [r for r in summary.results if r.verdict != "ERROR"]
    if metric == "ok_mean":
        vals = [float(getattr(r.timings, field_name, 0.0)) for r in valid if r.verdict == "OK"]
        return float(np.mean(vals)) if vals else 0.0
    if metric == "ng_mean":
        vals = [float(getattr(r.timings, field_name, 0.0)) for r in valid if r.verdict == "NG"]
        return float(np.mean(vals)) if vals else 0.0
    vals = [float(getattr(r.timings, field_name, 0.0)) for r in valid]
    if not vals:
        return 0.0
    if metric == "mean":
        return float(np.mean(vals))
    if metric == "p50":
        return float(np.median(vals))
    if metric == "p95":
        return float(np.percentile(vals, 95))
    return 0.0


# 以簡短折線表示依輸入順序排列的量測值。
def _sparkline_svg(values: list[float], stroke: str = "#1B59F8", uid: str = "sp") -> str:
    """Build a crisp inline royal-blue area sparkline SVG."""
    if not values:
        values = [0.0, 0.0]
    if len(values) == 1:
        values = [values[0], values[0]]
    w, h = 160.0, 32.0
    pad_y = 4.0
    vmin, vmax = min(values), max(values)
    span = vmax - vmin if vmax > vmin else 1.0
    pts: list[tuple[float, float]] = []
    n = len(values)
    for i, v in enumerate(values):
        x = (i / max(1, n - 1)) * w
        y = h - pad_y - ((v - vmin) / span) * (h - 2 * pad_y)
        pts.append((x, y))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{h:.1f} {poly} {w:.1f},{h:.1f}"
    return (
        f'<svg viewBox="0 0 {int(w)} {int(h)}" width="100%" height="32" preserveAspectRatio="none" '
        f'style="display:block;margin-top:8px;">'
        f'<defs><linearGradient id="g_{uid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{stroke}" stop-opacity="0.22"/>'
        f'<stop offset="100%" stop-color="{stroke}" stop-opacity="0.0"/>'
        f"</linearGradient></defs>"
        f'<polygon points="{area}" fill="url(#g_{uid})"/>'
        f'<polyline points="{poly}" fill="none" stroke="{stroke}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        f"</svg>"
    )


# 設定頁面配色和元件間距，並區分主頁面及側欄。
def inject_custom_css() -> None:
    """Apply crisp light analytics styling that stays readable even if Streamlit/OS starts in dark mode."""
    st.markdown(
        """
        <style>
        /* Force Light Color Scheme & Page/Sidebar Canvas */
        :root {
            color-scheme: light !important;
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: #F9F9FB !important;
            color: #111827 !important;
        }
        header[data-testid="stHeader"] {
            background-color: #F9F9FB !important;
            color: #374151 !important;
            border-bottom: 1px solid #EFF0F6;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        [data-testid="stToolbar"] {
            color: #374151 !important;
            fill: #374151 !important;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.8rem;
            max-width: 1360px;
        }
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {
            background-color: #FFFFFF !important;
            color: #111827 !important;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #EFF0F6;
            box-shadow: 2px 0 16px rgba(17, 24, 39, 0.025);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
        }

        /* Explicit High-Contrast Foreground Text (prevents white-on-white when OS/browser is dark) */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stCheckbox"] label,
        [data-testid="stCheckbox"] p,
        [data-testid="stToggle"] label,
        [data-testid="stToggle"] p,
        [data-testid="stRadio"] label,
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #111827 !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #374151 !important;
            font-weight: 600 !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #6B7280 !important;
        }
        [data-testid="stTooltipIcon"] svg {
            color: #6B7280 !important;
            fill: #6B7280 !important;
        }

        /* Sidebar Brand Mark */
        .dy-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.2rem 0 0.85rem 0;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid #EFF0F6;
        }
        .dy-brand-title {
            font-size: 1.22rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            color: #E31937 !important;
        }
        .dy-brand-tag {
            font-size: 0.72rem;
            font-weight: 600;
            color: #1B59F8 !important;
            background: #EEF4FF;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
        }

        /* Header Bar */
        .dy-page-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            padding-bottom: 0.9rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid #EFF0F6;
            flex-wrap: wrap;
        }
        .dy-page-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #111827 !important;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .dy-page-sub {
            font-size: 0.86rem;
            color: #6B7280 !important;
            margin-top: 0.25rem;
        }

        /* Native Tabs Styling -> Soft Pill Royal Blue */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #FFFFFF !important;
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid #EFF0F6;
            box-shadow: 0 2px 10px rgba(17, 24, 39, 0.03);
            margin-bottom: 0.9rem;
        }
        .stTabs [data-baseweb="tab"],
        .stTabs [data-baseweb="tab"] p {
            border-radius: 10px;
            color: #4B5563 !important;
            font-weight: 600 !important;
            font-size: 0.9rem;
            border: none !important;
            background: transparent !important;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.45rem 1rem;
        }
        .stTabs [aria-selected="true"],
        .stTabs [aria-selected="true"] p {
            background-color: #EEF4FF !important;
            color: #1B59F8 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Rounded Buttons */
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {
            border-radius: 12px;
            font-weight: 600;
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1px solid #D1D5DB !important;
            transition: all 0.16s ease;
        }
        div[data-testid="stButton"] > button p,
        div[data-testid="stDownloadButton"] > button p {
            color: #111827 !important;
        }
        div[data-testid="stButton"] > button:hover:not(:disabled),
        div[data-testid="stDownloadButton"] > button:hover:not(:disabled) {
            background-color: #EEF4FF !important;
            border-color: #1B59F8 !important;
            color: #1B59F8 !important;
        }
        div[data-testid="stButton"] > button:hover:not(:disabled) p,
        div[data-testid="stDownloadButton"] > button:hover:not(:disabled) p {
            color: #1B59F8 !important;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background-color: #1B59F8 !important;
            border-color: #1B59F8 !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(27, 89, 248, 0.22);
        }
        div[data-testid="stButton"] > button[kind="primary"] p {
            color: #FFFFFF !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover:not(:disabled) {
            background-color: #1648CC !important;
            border-color: #1648CC !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover:not(:disabled) p {
            color: #FFFFFF !important;
        }
        div[data-testid="stButton"] > button:disabled,
        div[data-testid="stDownloadButton"] > button:disabled {
            opacity: 0.55 !important;
        }

        /* Text Inputs, Number Inputs, Selectboxes & Popover Menus */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="textarea"] > div {
            border-radius: 12px !important;
            border: 1px solid #D1D5DB !important;
            background-color: #FFFFFF !important;
            color: #111827 !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="input"] input,
        div[data-baseweb="base-input"] input,
        div[data-baseweb="textarea"] textarea {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            background-color: transparent !important;
        }
        div[data-baseweb="input"] input::placeholder,
        div[data-baseweb="base-input"] input::placeholder {
            color: #9CA3AF !important;
            -webkit-text-fill-color: #9CA3AF !important;
        }
        div[data-baseweb="select"] svg {
            color: #4B5563 !important;
            fill: #4B5563 !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[role="listbox"] {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
            box-shadow: 0 10px 28px rgba(17, 24, 39, 0.1) !important;
        }
        li[role="option"] {
            background-color: #FFFFFF !important;
            color: #111827 !important;
        }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #EEF4FF !important;
            color: #1B59F8 !important;
        }

        /* Expanders, Alerts, File Uploader & Dialogs */
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary {
            background-color: #FFFFFF !important;
            color: #111827 !important;
        }
        div[data-testid="stExpander"] summary p,
        div[data-testid="stExpander"] summary svg {
            color: #111827 !important;
            fill: #374151 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stAlert"] {
            border-radius: 14px !important;
        }
        div[data-testid="stAlertContainer"] {
            border-radius: 14px !important;
            background-color: #F8FAFC !important;
            border: 1px solid #E5E7EB !important;
        }
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
            background-color: #E9FBF2 !important;
            border-color: #BBF7D0 !important;
        }
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
            background-color: #EEF4FF !important;
            border-color: #BFDBFE !important;
        }
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
            background-color: #FFFBEB !important;
            border-color: #FDE68A !important;
        }
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
            background-color: #FEF2F2 !important;
            border-color: #FECACA !important;
        }
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div {
            color: #111827 !important;
        }
        [data-testid="stToggle"] [data-baseweb="checkbox"] > div,
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] > span {
            border-color: #9CA3AF !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 1.5px dashed #CBD5E1 !important;
            border-radius: 16px !important;
            color: #111827 !important;
        }
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small {
            color: #374151 !important;
        }
        div[role="dialog"] {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border-radius: 18px !important;
            border: 1px solid #EFF0F6 !important;
        }
        div[role="dialog"] h1,
        div[role="dialog"] h2,
        div[role="dialog"] h3,
        div[role="dialog"] p,
        div[role="dialog"] li {
            color: #111827 !important;
        }
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] div[data-testid="stThumbValue"] {
            color: #374151 !important;
        }
        [data-testid="stCodeBlock"] pre {
            background-color: #F3F4F6 !important;
            color: #111827 !important;
            border-radius: 12px !important;
            border: 1px solid #E5E7EB !important;
        }

        /* Elevated White KPI Cards */
        .dy-kpi-card {
            background: #FFFFFF;
            border: 1px solid #EFF0F6;
            border-radius: 18px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 5px 20px rgba(17, 24, 39, 0.04);
            height: 100%;
        }
        .dy-kpi-label {
            font-size: 0.84rem;
            font-weight: 500;
            color: #6B7280;
            margin-bottom: 0.45rem;
        }
        .dy-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .dy-kpi-denom {
            font-size: 1rem;
            font-weight: 500;
            color: #9CA3AF;
            margin-left: 2px;
        }
        .dy-kpi-sub {
            font-size: 0.78rem;
            color: #6B7280;
            margin-top: 0.35rem;
        }
        .dy-kpi-sub-ok { color: #16A34A; font-weight: 600; }
        .dy-kpi-sub-ng { color: #E11D48; font-weight: 600; }

        /* Surface Section Card */
        .dy-surface-card {
            background: #FFFFFF;
            border: 1px solid #EFF0F6;
            border-radius: 18px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 5px 20px rgba(17, 24, 39, 0.04);
            margin-bottom: 1rem;
        }
        .dy-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #374151;
            margin-bottom: 0.85rem;
        }

        /* Gradient Pill Progress Bars (Figma Weakest / Strongest Style) */
        .dy-bar-row {
            margin-bottom: 0.78rem;
        }
        .dy-bar-row:last-child {
            margin-bottom: 0;
        }
        .dy-bar-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 0.32rem;
            font-size: 0.86rem;
        }
        .dy-bar-name {
            font-weight: 600;
            color: #111827;
        }
        .dy-bar-val {
            font-weight: 600;
            color: #374151;
        }
        .dy-bar-muted {
            font-weight: 500;
            color: #9CA3AF;
            margin-left: 4px;
            font-size: 0.8rem;
        }
        .dy-track-warm {
            width: 100%;
            height: 9px;
            background: #FEECEC;
            border-radius: 999px;
            overflow: hidden;
        }
        .dy-fill-warm {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #FFBF1A 0%, #FF4080 100%);
        }
        .dy-track-mint {
            width: 100%;
            height: 9px;
            background: #E9FBF2;
            border-radius: 999px;
            overflow: hidden;
        }
        .dy-fill-mint {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #2FEA9B 0%, #52D96B 100%);
        }
        .dy-track-blue {
            width: 100%;
            height: 9px;
            background: #EEF4FF;
            border-radius: 999px;
            overflow: hidden;
        }
        .dy-fill-blue {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #4F83FF 0%, #1B59F8 100%);
        }

        /* Verdict Banner Card */
        .dy-verdict-card {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1rem 1.25rem;
            border-radius: 18px;
            border: 1px solid #EFF0F6;
            background: #FFFFFF;
            box-shadow: 0 5px 20px rgba(17, 24, 39, 0.04);
            margin-bottom: 1rem;
            flex-wrap: wrap;
        }
        .dy-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 74px;
            padding: 0.36rem 0.95rem;
            border-radius: 999px;
            font-weight: 800;
            font-size: 1.05rem;
            letter-spacing: 0.06em;
        }
        .dy-badge-ok {
            background: #E9FBF2;
            color: #15803D;
            border: 1px solid #BBF7D0;
        }
        .dy-badge-ng {
            background: #FEF2F2;
            color: #DC2626;
            border: 1px solid #FECACA;
        }
        .dy-badge-err {
            background: #FFFBEB;
            color: #B45309;
            border: 1px solid #FDE68A;
        }
        .dy-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.84rem;
            color: #4B5563;
        }
        .dy-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #EEF4FF;
            color: #1B59F8;
            margin-right: 0.35rem;
        }
        .dy-mock-banner {
            padding: 0.7rem 1rem;
            border-radius: 14px;
            border: 1px solid #FDE68A;
            background: #FFFBEB;
            color: #92400E;
            margin-bottom: 0.9rem;
            font-size: 0.88rem;
        }

        /* Clean Streamlit Dataframes & Expanders */
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border-radius: 16px;
            border: 1px solid #EFF0F6;
            box-shadow: 0 4px 16px rgba(17, 24, 39, 0.03);
            overflow: hidden;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #EFF0F6;
            border-radius: 16px;
            padding: 0.85rem 1rem;
            box-shadow: 0 4px 16px rgba(17, 24, 39, 0.035);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card_html(
    label: str,
    value: str,
    *,
    denom: str = "",
    subtitle: str = "",
    sub_class: str = "",
    spark_values: list[float] | None = None,
    spark_id: str = "",
) -> str:
    denom_html = f'<span class="dy-kpi-denom">{html.escape(denom)}</span>' if denom else ""
    sub_html = (
        f'<div class="dy-kpi-sub {sub_class}">{html.escape(subtitle)}</div>' if subtitle else ""
    )
    spark_html = _sparkline_svg(spark_values, "#1B59F8", spark_id) if spark_values is not None else ""
    return (
        f'<div class="dy-kpi-card">'
        f'<div class="dy-kpi-label">{html.escape(label)}</div>'
        f'<div class="dy-kpi-value">{html.escape(value)}{denom_html}</div>'
        f"{sub_html}{spark_html}"
        f"</div>"
    )


# 將本批的 OK、NG、錯誤張數和瑕疵統計呈現在結果上方。
def render_summary_metrics(summary: BatchRunSummary) -> None:
    """Render elevated white KPI cards with optional blue sparklines matching the light analytics palette."""
    total = max(1, summary.total_images)
    ok_pct = summary.ok_count / total * 100.0
    ng_pct = summary.ng_count / total * 100.0

    s1_mean = _field_stat(summary, "stage1_ms", "mean")
    s2_ng_mean = _field_stat(summary, "stage2_total_ms", "ng_mean")
    total_mean = _field_stat(summary, "total_infer_ms", "mean")
    fps = float((summary.timing_stats or {}).get("fps", 1000.0 / total_mean if total_mean > 0 else 0.0))

    valid = [r for r in summary.results if r.verdict != "ERROR"]
    s1_series = [r.timings.stage1_ms for r in valid] or [s1_mean]
    s2_series = [r.timings.stage2_total_ms for r in valid if r.verdict == "NG"] or [s2_ng_mean]
    tot_series = [r.timings.total_infer_ms for r in valid] or [total_mean]

    r1 = st.columns(4)
    r1[0].markdown(
        _kpi_card_html("檢測總張數", f"{summary.total_images}", subtitle=f"純模型吞吐 {fps:.2f} FPS"),
        unsafe_allow_html=True,
    )
    r1[1].markdown(
        _kpi_card_html(
            "OK 正常張數",
            f"{summary.ok_count}",
            denom=f"/{summary.total_images}",
            subtitle=f"良率 {ok_pct:.1f}%",
            sub_class="dy-kpi-sub-ok",
        ),
        unsafe_allow_html=True,
    )
    r1[2].markdown(
        _kpi_card_html(
            "NG 異常張數",
            f"{summary.ng_count}",
            denom=f"/{summary.total_images}",
            subtitle=f"異常率 {ng_pct:.1f}%",
            sub_class="dy-kpi-sub-ng",
        ),
        unsafe_allow_html=True,
    )
    r1[3].markdown(
        _kpi_card_html(
            "檢出瑕疵總數",
            f"{summary.total_defects}",
            subtitle=f"平均每張 NG {summary.total_defects / max(1, summary.ng_count):.2f} 處"
            if summary.ng_count
            else "無檢出瑕疵",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    r2 = st.columns(3)
    r2[0].markdown(
        _kpi_card_html(
            "平均 Stage 1 耗時",
            f"{s1_mean:.1f} ms",
            spark_values=s1_series,
            spark_id="s1",
        ),
        unsafe_allow_html=True,
    )
    r2[1].markdown(
        _kpi_card_html(
            "NG 平均 Stage 2 耗時",
            f"{s2_ng_mean:.1f} ms",
            spark_values=s2_series,
            spark_id="s2",
        ),
        unsafe_allow_html=True,
    )
    r2[2].markdown(
        _kpi_card_html(
            "平均總推論耗時 (S1 + S2)",
            f"{total_mean:.1f} ms",
            spark_values=tot_series,
            spark_id="tot",
        ),
        unsafe_allow_html=True,
    )


def _render_progress_cards(summary: BatchRunSummary) -> None:
    """Render two soft-gradient progress cards (defect hotspots & stage share) matching the Figma palette."""
    # Left: Top defect classes (warm coral-orange gradient)
    counts: dict[str, int] = {}
    for r in summary.results:
        for d in r.defects:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
    top_defects = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    total_def = max(1, sum(counts.values()))

    # Right: NG latency share per stage (mint-emerald / royal-blue gradient)
    ng_total = _field_stat(summary, "total_infer_ms", "ng_mean")
    stage_shares = []
    for field_name, label, _grp, _color in STAGE_SPECS:
        val = _field_stat(summary, field_name, "ng_mean")
        pct = (val / ng_total * 100.0) if ng_total > 1e-6 else 0.0
        stage_shares.append((label, val, pct))
    top_stages = sorted(stage_shares, key=lambda x: -x[1])[:5]

    c_left, c_right = st.columns(2)
    with c_left:
        if top_defects:
            rows_html = []
            for name, cnt in top_defects:
                pct = cnt / total_def * 100.0
                rows_html.append(
                    f'<div class="dy-bar-row">'
                    f'<div class="dy-bar-head">'
                    f'<span class="dy-bar-name">{html.escape(name)}</span>'
                    f'<span class="dy-bar-val">{cnt} 處<span class="dy-bar-muted">({pct:.1f}%)</span></span>'
                    f"</div>"
                    f'<div class="dy-track-warm"><div class="dy-fill-warm" style="width:{min(100.0, max(4.0, pct)):.1f}%;"></div></div>'
                    f"</div>"
                )
            body = "".join(rows_html)
        else:
            body = '<div style="color:#9CA3AF;font-size:0.88rem;">本批次未檢出任何瑕疵。</div>'
        st.markdown(
            f'<div class="dy-surface-card"><div class="dy-card-title">高頻瑕疵類型分布</div>{body}</div>',
            unsafe_allow_html=True,
        )

    with c_right:
        if ng_total > 1e-6:
            rows_html = []
            for label, val, pct in top_stages:
                rows_html.append(
                    f'<div class="dy-bar-row">'
                    f'<div class="dy-bar-head">'
                    f'<span class="dy-bar-name">{html.escape(label)}</span>'
                    f'<span class="dy-bar-val">{val:.1f} ms<span class="dy-bar-muted">({pct:.1f}%)</span></span>'
                    f"</div>"
                    f'<div class="dy-track-mint"><div class="dy-fill-mint" style="width:{min(100.0, max(3.0, pct)):.1f}%;"></div></div>'
                    f"</div>"
                )
            body = "".join(rows_html)
        else:
            s1_enc = _field_stat(summary, "s1_encoder_ms", "mean")
            s1_gate = _field_stat(summary, "s1_gate_ms", "mean")
            s1_tot = max(1e-6, s1_enc + s1_gate)
            rows_html = []
            for label, val in (("S1.1 DINOv3 Encoder", s1_enc), ("S1.2 Arm A + Head + G1 Gate", s1_gate)):
                pct = val / s1_tot * 100.0
                rows_html.append(
                    f'<div class="dy-bar-row">'
                    f'<div class="dy-bar-head">'
                    f'<span class="dy-bar-name">{html.escape(label)}</span>'
                    f'<span class="dy-bar-val">{val:.1f} ms<span class="dy-bar-muted">({pct:.1f}%)</span></span>'
                    f"</div>"
                    f'<div class="dy-track-blue"><div class="dy-fill-blue" style="width:{min(100.0, max(3.0, pct)):.1f}%;"></div></div>'
                    f"</div>"
                )
            body = "".join(rows_html)
        st.markdown(
            f'<div class="dy-surface-card"><div class="dy-card-title">推論瓶頸階段佔比（Top 5）</div>{body}</div>',
            unsafe_allow_html=True,
        )


def _stage_breakdown_rows(summary: BatchRunSummary) -> pd.DataFrame:
    ng_total = _field_stat(summary, "total_infer_ms", "ng_mean")

    rows: list[dict[str, Any]] = []
    for field_name, label, group, _color in STAGE_SPECS:
        ng_val = _field_stat(summary, field_name, "ng_mean")
        rows.append(
            {
                "階段群組": group,
                "子階段名稱": label,
                "全體平均 (ms)": round(_field_stat(summary, field_name, "mean"), 2),
                "p50 (ms)": round(_field_stat(summary, field_name, "p50"), 2),
                "p95 (ms)": round(_field_stat(summary, field_name, "p95"), 2),
                "OK 平均 (ms)": round(_field_stat(summary, field_name, "ok_mean"), 2),
                "NG 平均 (ms)": round(ng_val, 2),
                "NG 耗時佔比 (%)": round(ng_val / ng_total * 100.0, 1) if ng_total > 1e-6 else 0.0,
            }
        )

    summary_rows = [
        ("合計", "Stage 1 合計", "stage1_ms"),
        ("合計", "Stage 2 合計", "stage2_total_ms"),
        ("合計", "純模型推論總計 (S1 + S2)", "total_infer_ms"),
        ("附屬", "影像讀取與轉換 (I/O)", "io_ms"),
        ("附屬", "視覺化繪製與存檔", "render_save_ms"),
    ]
    for grp, title, key in summary_rows:
        ng_val = _field_stat(summary, key, "ng_mean")
        show_pct = key in ("stage1_ms", "stage2_total_ms", "total_infer_ms") and ng_total > 1e-6
        rows.append(
            {
                "階段群組": grp,
                "子階段名稱": title,
                "全體平均 (ms)": round(_field_stat(summary, key, "mean"), 2),
                "p50 (ms)": round(_field_stat(summary, key, "p50"), 2),
                "p95 (ms)": round(_field_stat(summary, key, "p95"), 2),
                "OK 平均 (ms)": round(_field_stat(summary, key, "ok_mean"), 2),
                "NG 平均 (ms)": round(ng_val, 2),
                "NG 耗時佔比 (%)": round(ng_val / ng_total * 100.0, 1) if show_pct else None,
            }
        )
    return pd.DataFrame(rows)


# 分開顯示批次彙整與逐張耗時，方便找出較慢的推論階段。
def render_timing_breakdown(summary: BatchRunSummary) -> None:
    """Visualize Stage 1 and Stage 2 five-substage latency across the batch."""
    st.subheader("推論速度拆解（Stage 1 + Stage 2 五子階段）")
    _render_progress_cards(summary)

    chart_records: list[dict[str, Any]] = []
    cohorts = [("NG 平均", "ng_mean"), ("全體平均", "mean"), ("OK 平均", "ok_mean")]
    order_labels = [label for _, label, _, _ in STAGE_SPECS]
    color_hexes = [color for _, _, _, color in STAGE_SPECS]

    for cohort_name, metric_key in cohorts:
        if _field_stat(summary, "total_infer_ms", metric_key) <= 0.0:
            continue
        for idx, (field_name, label, group, _) in enumerate(STAGE_SPECS):
            chart_records.append(
                {
                    "統計群組": cohort_name,
                    "子階段": label,
                    "階段": group,
                    "耗時 (ms)": round(_field_stat(summary, field_name, metric_key), 2),
                    "順序": idx,
                }
            )

    if chart_records:
        chart_df = pd.DataFrame(chart_records)
        if HAS_ALTAIR and alt is not None:
            chart = (
                alt.Chart(chart_df)
                .mark_bar(height=26, cornerRadiusEnd=4)
                .encode(
                    x=alt.X(
                        "sum(耗時 (ms)):Q",
                        title="推論耗時 (ms)",
                        axis=alt.Axis(gridColor="#F3F4F6", labelColor="#6B7280", titleColor="#6B7280"),
                    ),
                    y=alt.Y(
                        "統計群組:N",
                        sort=["NG 平均", "全體平均", "OK 平均"],
                        title="",
                        axis=alt.Axis(labelColor="#374151", labelFontWeight=600),
                    ),
                    color=alt.Color(
                        "子階段:N",
                        scale=alt.Scale(domain=order_labels, range=color_hexes),
                        legend=alt.Legend(orient="bottom", columns=3, title="推論階段細分", labelColor="#4B5563"),
                    ),
                    order=alt.Order("順序:Q"),
                    tooltip=["統計群組", "階段", "子階段", "耗時 (ms)"],
                )
                .properties(height=185, background="#FFFFFF")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")
        else:
            pivot = chart_df.pivot_table(index="統計群組", columns="子階段", values="耗時 (ms)", aggfunc="sum")
            st.bar_chart(pivot)

    st.dataframe(_stage_breakdown_rows(summary), width="stretch", hide_index=True)

    with st.expander("查看逐張影像推論速度表", expanded=False):
        per_img_rows = []
        for r in summary.results:
            t = r.timings
            per_img_rows.append(
                {
                    "影像路徑": r.relative_path,
                    "判決": r.verdict,
                    "產品": r.predicted_product or "-",
                    "瑕疵數": r.defect_count,
                    "S1 Encoder": round(t.s1_encoder_ms, 2),
                    "S1 Gate": round(t.s1_gate_ms, 2),
                    "Stage 1 (ms)": round(t.stage1_ms, 2),
                    "S2.1 Route+Heat": round(t.s2_route_heat_ms, 2),
                    "S2.2 YOLO+Cluster": round(t.s2_yolo_cluster_ms, 2),
                    "S2.3 ROI+Verify": round(t.s2_roi_verifier_ms, 2),
                    "S2.4 RefinerV2": round(t.s2_refiner_v2_ms, 2),
                    "S2.5 Post+Cls": round(t.s2_post_classify_ms, 2),
                    "Stage 2 (ms)": round(t.stage2_total_ms, 2),
                    "Total (ms)": round(t.total_infer_ms, 2),
                }
            )
        st.dataframe(pd.DataFrame(per_img_rows), width="stretch", hide_index=True)


def _render_single_timing(result: InferenceResult) -> None:
    t = result.timings
    st.markdown("**單張推論速度細分**")
    mcols = st.columns(5)
    mcols[0].metric("Stage 1", f"{t.stage1_ms:.1f} ms", f"Enc {t.s1_encoder_ms:.1f} / Gate {t.s1_gate_ms:.1f}")
    mcols[1].metric("Stage 2 合計", f"{t.stage2_total_ms:.1f} ms")
    mcols[2].metric("純推論總計", f"{t.total_infer_ms:.1f} ms")
    mcols[3].metric("讀檔 I/O", f"{t.io_ms:.1f} ms")
    mcols[4].metric("繪圖與存檔", f"{t.render_save_ms:.1f} ms")

    rows = []
    total_ref = max(1e-6, float(t.total_infer_ms))
    for idx, (field_name, label, group, color) in enumerate(STAGE_SPECS):
        val = float(getattr(t, field_name, 0.0))
        rows.append(
            {
                "順序": idx,
                "群組": group,
                "子階段": label,
                "耗時 (ms)": round(val, 2),
                "佔比 (%)": round(val / total_ref * 100.0, 1) if t.total_infer_ms > 0 else 0.0,
                "顏色": color,
            }
        )
    df = pd.DataFrame(rows)
    if HAS_ALTAIR and alt is not None and t.total_infer_ms > 0:
        order_labels = [label for _, label, _, _ in STAGE_SPECS]
        color_hexes = [color for _, _, _, color in STAGE_SPECS]
        chart = (
            alt.Chart(df)
            .mark_bar(height=18, cornerRadiusEnd=6)
            .encode(
                x=alt.X(
                    "耗時 (ms):Q",
                    title="耗時 (ms)",
                    axis=alt.Axis(gridColor="#F3F4F6", labelColor="#6B7280", titleColor="#6B7280"),
                ),
                y=alt.Y(
                    "子階段:N",
                    sort=order_labels,
                    title="",
                    axis=alt.Axis(labelColor="#374151"),
                ),
                color=alt.Color(
                    "子階段:N",
                    scale=alt.Scale(domain=order_labels, range=color_hexes),
                    legend=None,
                ),
                tooltip=["群組", "子階段", "耗時 (ms)", "佔比 (%)"],
            )
            .properties(height=215, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, width="stretch")
    st.dataframe(df[["群組", "子階段", "耗時 (ms)", "佔比 (%)"]], width="stretch", hide_index=True)


def _render_verdict_header(result: InferenceResult) -> None:
    badge_cls = {
        "OK": "dy-badge-ok",
        "NG": "dy-badge-ng",
        "ERROR": "dy-badge-err",
    }.get(result.verdict, "dy-badge-err")
    h, w = result.image_size_hw
    product_text = result.predicted_product or "未觸發 / -"
    r1_note = ""
    if result.r1_fallback_triggered:
        r1_note = " ｜ R1 補救已觸發（成功救回）" if result.r1_fallback_rescued else " ｜ R1 補救已觸發（未通過）"

    st.markdown(
        f"""
        <div class="dy-verdict-card">
            <div style="display:flex;align-items:center;gap:0.95rem;flex-wrap:wrap;">
                <span class="dy-badge {badge_cls}">{html.escape(result.verdict)}</span>
                <div>
                    <div style="font-weight:700;font-size:1.02rem;color:#111827;">{html.escape(result.relative_path)}</div>
                    <div class="dy-mono">
                        解析度: {w} × {h} ｜ 預測產品: <b style="color:#111827;">{html.escape(product_text)}</b> ｜
                        Stage 1 分數: <b style="color:#111827;">{result.gate_score:.4f}</b>（門檻 {result.gate_threshold:.4f}, {html.escape(result.stage1_cap)}）｜
                        瑕疵數量: <b style="color:#111827;">{result.defect_count}</b>{html.escape(r1_note)}
                    </div>
                </div>
            </div>
            <div style="text-align:right;">
                <span class="dy-pill">{html.escape(result.route)}</span>
                <span class="dy-pill">Fold F{result.fold}</span>
                <span class="dy-pill">{html.escape(result.device)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _align_original_to_annotated(orig_img: Image.Image, ann_img: Image.Image) -> Image.Image:
    """Pad the original image with matching top/bottom bars so side-by-side views align pixel-for-pixel."""
    orig_w, orig_h = orig_img.size
    ann_w, ann_h = ann_img.size
    if ann_w < orig_w or ann_h <= orig_h:
        return orig_img

    # Matches visualizer.render_result header height: font size = max(13, min(24, width // 55)), 2 header rows
    font_size = max(13, min(24, orig_w // 55))
    font = ImageFont.load_default(size=font_size)
    line_h = font.size + 9
    expected_top = line_h * 2 + 12
    top = expected_top if expected_top <= (ann_h - orig_h) else (ann_h - orig_h) // 2

    canvas = Image.new("RGB", (ann_w, ann_h), "#161c24")
    canvas.paste(orig_img, (0, top))
    draw = ImageDraw.Draw(canvas)
    if top >= line_h + 12:
        draw.text((12, 6), f"ORIGINAL  |  {orig_w} × {orig_h}", font=font, fill="#e5e7eb")
        if top >= line_h * 2 + 8:
            draw.text((12, 6 + line_h), "Unmodified input image", font=font, fill="#9ca3af")
    return canvas


# 使用工作階段的選取索引同步下拉選單、導航按鈕及影像內容。
def render_image_inspector(summary: BatchRunSummary) -> None:
    """Interactive per-image inspector with OK/NG filter, visual comparison, defect table, and speed chart."""
    st.subheader("檢測結果影像與瑕疵檢視器")
    if not summary.results:
        st.info("本次執行沒有可顯示的影像結果。")
        return

    fcol1, fcol2, fcol3 = st.columns([2, 3, 2])
    filter_choice = fcol1.selectbox(
        "結果篩選",
        options=["全部", "僅 NG", "僅 OK", "僅有瑕疵", "僅錯誤"],
        index=0,
        key="dy_inspector_filter",
    )

    filtered = summary.results
    if filter_choice == "僅 NG":
        filtered = [r for r in summary.results if r.verdict == "NG"]
    elif filter_choice == "僅 OK":
        filtered = [r for r in summary.results if r.verdict == "OK"]
    elif filter_choice == "僅有瑕疵":
        filtered = [r for r in summary.results if r.defect_count > 0]
    elif filter_choice == "僅錯誤":
        filtered = [r for r in summary.results if r.verdict == "ERROR"]

    if not filtered:
        st.warning(f"在「{filter_choice}」篩選條件下沒有符合的影像。")
        return

    idx_key = "dy_inspector_idx"
    if st.session_state.get(idx_key, 0) >= len(filtered):
        st.session_state[idx_key] = 0

    def move_selection(offset: int) -> None:
        st.session_state[idx_key] = (st.session_state[idx_key] + offset) % len(filtered)

    with fcol3:
        st.write("")
        b1, b2 = st.columns(2)
        b1.button("⬅ 上一張", width="stretch", disabled=len(filtered) <= 1, on_click=move_selection, args=(-1,))
        b2.button("下一張 ➡", width="stretch", disabled=len(filtered) <= 1, on_click=move_selection, args=(1,))

    labels = [
        f"[{i + 1}/{len(filtered)}] [{r.verdict}] {r.relative_path}（瑕疵 {r.defect_count}）"
        for i, r in enumerate(filtered)
    ]
    selected_idx = fcol2.selectbox(
        "選擇檢視影像",
        options=list(range(len(filtered))),
        format_func=lambda i: labels[i],
        key=idx_key,
    )
    result = filtered[selected_idx]

    _render_verdict_header(result)

    if result.verdict == "ERROR":
        st.error(f"推論發生錯誤：{result.error}")
        return

    has_heat = bool(result.heatmap_path and Path(result.heatmap_path).is_file())
    if has_heat:
        t_pair, t_ann, t_heat = st.tabs(["原圖 vs 標註結果", "標註結果大圖", "Stage 1 異常熱圖"])
    else:
        t_pair, t_ann = st.tabs(["原圖 vs 標註結果", "標註結果大圖"])
        t_heat = None

    with t_pair:
        c_orig, c_ann = st.columns(2)
        orig_path = Path(result.image_path)
        ann_path = Path(result.annotated_image_path) if result.annotated_image_path else None

        orig_rgb_img: Image.Image | None = None
        ann_rgb_img: Image.Image | None = None
        if orig_path.is_file():
            with Image.open(orig_path) as im:
                orig_rgb_img = im.convert("RGB")
        if ann_path and ann_path.is_file():
            with Image.open(ann_path) as im:
                ann_rgb_img = im.convert("RGB")

        if orig_rgb_img is not None:
            display_orig = (
                _align_original_to_annotated(orig_rgb_img, ann_rgb_img)
                if ann_rgb_img is not None
                else orig_rgb_img
            )
            c_orig.image(display_orig, caption="原始輸入影像", width="stretch")
        else:
            c_orig.info("原始影像路徑不存在。")

        if ann_rgb_img is not None:
            c_ann.image(ann_rgb_img, caption="檢測結果標註影像（含 OK/NG、邊界框/遮罩、座標）", width="stretch")
        else:
            c_ann.warning("找不到已輸出的標註影像檔。")

    with t_ann:
        ann_path = Path(result.annotated_image_path) if result.annotated_image_path else None
        if ann_path and ann_path.is_file():
            with Image.open(ann_path) as im:
                st.image(im.convert("RGB"), caption=f"輸出檔案：{ann_path}", width="stretch")
            st.download_button(
                label="下載此張標註結果影像 (PNG)",
                data=ann_path.read_bytes(),
                file_name=ann_path.name,
                mime="image/png",
                key=f"dl_img_{selected_idx}_{ann_path.name}",
            )

    if t_heat is not None and result.heatmap_path:
        with t_heat:
            hp = Path(result.heatmap_path)
            if hp.is_file():
                with Image.open(hp) as im:
                    st.image(im.convert("RGB"), caption="Stage 1 Arm A 異常熱圖疊加", width="stretch")

    st.markdown("**瑕疵明細表（種類標籤、信心度、數量與座標位置）**")
    if result.defects:
        defect_rows = []
        for d in result.defects:
            x1, y1, x2, y2 = d.bbox_xyxy
            _, _, bw, bh = d.bbox_xywh
            cx, cy = d.center_xy
            defect_rows.append(
                {
                    "編號": f"#{d.defect_id}",
                    "瑕疵標籤 (Label)": d.class_name,
                    "瑕疵類型": d.defect_type,
                    "定位信心度 (Det)": round(float(d.det_confidence), 4),
                    "分類信心度 (Cls)": round(float(d.cls_confidence), 4),
                    "成員投票": f"{d.votes}/{d.total_members}",
                    "邊界框 (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                    "寬×高 (px)": f"{bw} × {bh}",
                    "中心座標 (cx, cy)": f"({cx:.1f}, {cy:.1f})",
                    "遮罩面積 (px)": d.mask_area_px,
                    "面積佔比 (%)": round(float(d.mask_area_ratio) * 100.0, 3),
                }
            )
        st.dataframe(pd.DataFrame(defect_rows), width="stretch", hide_index=True)
    elif result.verdict == "NG":
        st.warning("Stage 1 判定為 NG（異常分數達門檻），但 Stage 2 無候選通過最終門檻（瑕疵數量 = 0）。")
    else:
        st.success("Stage 1 判定為 OK（正常品），已早退略過 Stage 2（瑕疵數量 = 0）。")

    _render_single_timing(result)


# 呈現本次成果路徑，並提供已產生的報表檔案。
def render_outputs_and_logs(summary: BatchRunSummary) -> None:
    """Display output paths, download buttons, and inline log viewer."""
    st.subheader("自動輸出檔案與 Log 紀錄")
    st.markdown("本次檢測結果（標註影像、遮罩與所有紀錄檔）已自動輸出至：")
    st.code(summary.output_dir, language="text")

    file_specs = [
        ("下載完整 JSON (results.json)", Path(summary.results_json_path), "application/json"),
        ("下載逐圖摘要 (summary.csv)", Path(summary.summary_csv_path), "text/csv"),
        ("下載逐瑕疵座標表 (defects.csv)", Path(summary.defects_csv_path), "text/csv"),
        ("下載執行日誌 (inference.log)", Path(summary.log_path), "text/plain"),
    ]
    dcols = st.columns(4)
    for col, (label, path, mime) in zip(dcols, file_specs):
        if path.is_file():
            col.download_button(
                label=label,
                data=path.read_bytes(),
                file_name=path.name,
                mime=mime,
                width="stretch",
                key=f"dl_{path.name}_{summary.output_dir}",
            )
        else:
            col.button(label=f"{path.name} 不存在", disabled=True, width="stretch")

    log_path = Path(summary.log_path)
    if log_path.is_file():
        with st.expander("展開檢視 inference.log", expanded=False):
            st.code(log_path.read_text(encoding="utf-8", errors="replace"), language="text")
