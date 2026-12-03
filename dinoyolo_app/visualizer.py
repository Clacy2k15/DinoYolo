# 將瑕疵框、遮罩、座標與熱圖轉成可檢視的原圖尺寸成果。
"""Render RGB inspection overlays at the original image scale."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schemas import InferenceResult, OverlayMode


COLORS = ((255, 108, 97), (87, 203, 255), (255, 196, 95), (176, 135, 255))


# 依疊圖選項繪製框或遮罩，並將標籤位置限制在畫面內。
def render_result(
    rgb: np.ndarray,
    result: InferenceResult,
    *,
    overlay_mode: OverlayMode = "both",
    mask_alpha: float = 0.38,
    show_footer_coords: bool = True,
) -> np.ndarray:
    if overlay_mode not in ("both", "bbox", "mask") or not 0 <= mask_alpha <= 1:
        raise ValueError("Invalid overlay mode or mask opacity")
    pixels = rgb.copy()
    height, width = pixels.shape[:2]
    if overlay_mode != "bbox":
        for index, defect in enumerate(result.defects):
            if defect.mask is not None:
                mask = defect.mask.astype(bool, copy=False)
                color = COLORS[index % len(COLORS)]
                pixels[mask] = np.rint(pixels[mask] * (1 - mask_alpha) + np.asarray(color) * mask_alpha)

    font = ImageFont.load_default(size=max(13, min(24, width // 55)))
    rows = [
        f"{result.verdict}  |  {result.predicted_product or '-'}  |  {result.defect_count} defects",
        f"Gate {result.gate_score:.5f} / {result.gate_threshold:.5f}  |  {result.timings.total_infer_ms:.1f} ms",
    ]
    footer = [
        f"#{d.defect_id} {d.defect_type}  xyxy {tuple(d.bbox_xyxy)}  |  mask {d.mask_area_px} px"
        for d in result.defects
    ] if show_footer_coords else []
    line = font.size + 9
    top = line * len(rows) + 12
    bottom = line * len(footer) + 12 if footer else 0
    canvas_width = max(width, *(int(font.getlength(row)) + 24 for row in rows + footer))
    canvas = Image.new("RGB", (canvas_width, top + height + bottom), "#161c24")
    canvas.paste(Image.fromarray(pixels), (0, top))
    draw = ImageDraw.Draw(canvas)
    status_color = {"OK": "#77e4aa", "NG": "#ff8b81", "ERROR": "#ffc56e"}[result.verdict]
    for index, row in enumerate(rows):
        draw.text((12, 6 + line * index), row, font=font, fill=status_color if index == 0 else "white")
    for index, row in enumerate(footer):
        draw.text((12, top + height + 6 + line * index), row, font=font, fill="white")
    for index, defect in enumerate(result.defects):
        x1, y1, x2, y2 = defect.bbox_xyxy
        color = COLORS[index % len(COLORS)]
        if overlay_mode != "mask":
            draw.rectangle((x1, top + y1, max(x1, x2 - 1), top + max(y1, y2 - 1)),
                           outline=color, width=max(1, width // 380))
        name = f"#{defect.defect_id} {defect.defect_type}  det {defect.det_confidence:.2f}  cls {defect.cls_confidence:.2f}"
        label_width = int(font.getlength(name)) + 8
        x = max(0, min(x1, width - label_width))
        y = top + max(0, y1 - line)
        draw.rectangle((x, y, min(x + label_width, width - 1), y + line - 1), fill="#161c24")
        draw.text((x + 4, y + 2), name, font=font, fill=color)
    return np.asarray(canvas).copy()


# 將熱圖對齊原圖大小，再以顏色疊圖顯示異常區域。
def render_heatmap_overlay(rgb: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError("Heatmap opacity must be between 0 and 1")
    heat = np.nan_to_num(np.asarray(anomaly_map, dtype=np.float32), nan=0., posinf=0., neginf=0.)
    low, high = heat.min(), heat.max()
    if high <= low:
        return rgb.copy()
    heat = (heat - low) / (high - low)
    heat = np.asarray(Image.fromarray(heat).resize(rgb.shape[1::-1], Image.Resampling.BILINEAR))
    colors = np.column_stack((np.clip(heat * 2, 0, 1), np.maximum(0, 2 * heat - 1), 1 - heat))
    return np.rint((1 - alpha) * rgb + alpha * 255 * colors.reshape(rgb.shape)).astype(np.uint8)
