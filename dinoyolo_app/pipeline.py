# 掃描輸入路徑、逐張執行推論，並保存圖像和批次報表。
"""Schedule single-image inference and create batch outputs."""

from datetime import datetime
from pathlib import Path
import time
from typing import Callable, Optional, TYPE_CHECKING

import numpy as np
from PIL import Image

from .logger import timing_stats, write_logs
from .schemas import BatchRunSummary, InferenceConfig, InferenceResult, TimingBreakdown
from .visualizer import render_heatmap_overlay, render_result

if TYPE_CHECKING:
    from .engine import DinoyoloEngine


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif", ".jfif"}


# 接受單檔或目錄，依副檔名、遞迴與排除規則整理輸入清單。
def discover_images(input_path: str | Path, recursive: bool = False,
                    exclude_dirs: tuple[str, ...] = ("ground_truth",)) -> list[Path]:
    path = Path(input_path).expanduser()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    excluded = {name.casefold() for name in exclude_dirs}
    candidates = path.rglob("*") if recursive else path.iterdir()
    return sorted(item for item in candidates if item.suffix.lower() in IMAGE_EXTENSIONS
                  and not excluded.intersection(p.casefold() for p in item.relative_to(path).parts[:-1])
                  and item.is_file())


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def save_png(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return str(path)


# 根據推論設定儲存標註圖，選擇性寫出瑕疵遮罩和異常熱圖。
def _render(output, relative, rgb, result, heat, config):
    start = time.perf_counter()
    result.annotated_image_path = save_png(
        output / "annotated" / relative.with_suffix(".png"),
        render_result(rgb, result, overlay_mode=config.overlay_mode, mask_alpha=config.mask_alpha,
                      show_footer_coords=config.show_footer_coords),
    )
    if config.save_masks:
        for defect in result.defects:
            if defect.mask is not None:
                name = f"{relative.stem}_defect_{defect.defect_id}.png"
                result.mask_paths.append(save_png(output / "masks" / relative.with_name(name),
                                                  defect.mask.astype(np.uint8) * 255))
    if config.save_heatmap and heat is not None:
        result.heatmap_path = save_png(output / "heatmaps" / relative.with_suffix(".png"),
                                       render_heatmap_overlay(rgb, heat))
    result.timings.render_save_ms = (time.perf_counter() - start) * 1000


# 保留來源的相對路徑，避免子資料夾裡的同名影像覆寫成果。
def run_batch(
    engine: "DinoyoloEngine",
    inputs: str | Path | list[Path],
    output_dir: Optional[str | Path],
    config: InferenceConfig,
    progress_callback: Optional[Callable[[int, int, InferenceResult], None]] = None,
    *,
    recursive: bool = False,
    exclude_dirs: tuple[str, ...] = ("ground_truth",),
) -> BatchRunSummary:
    from os.path import commonpath

    from .engine import get_device_info

    if isinstance(inputs, list):
        paths = list(dict.fromkeys(Path(p).absolute() for p in inputs))
        root = Path(commonpath([p.parent for p in paths])) if paths else Path.cwd()
    else:
        source = Path(inputs).expanduser().absolute()
        paths = discover_images(source, recursive, exclude_dirs)
        root = source.parent if source.is_file() else source
    output = Path(output_dir or f"outputs/run_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    paths = [p for p in paths if not any(p.resolve().is_relative_to(output / folder)
                                        for folder in ("annotated", "heatmaps", "masks", "logs"))]
    if not paths:
        raise ValueError("No input images found")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (output / "annotated").mkdir(exist_ok=True)
    results = []
    used_png = set()
    for i, path in enumerate(paths, 1):
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = Path(path.name)
        start = time.perf_counter()
        try:
            rgb = read_rgb(path)
        except (OSError, ValueError) as exc:
            result = InferenceResult(
                str(path), relative.as_posix(), [0, 0], "ERROR", 0., 0.,
                config.stage1_cap, None, 0, [], False, False,
                TimingBreakdown(io_ms=(time.perf_counter() - start) * 1000),
                config.fold, config.route, config.policy, str(getattr(engine, "device", config.device)),
                datetime.now().astimezone().isoformat(), error=str(exc),
            )
        else:
            io_ms = (time.perf_counter() - start) * 1000
            result, heat = engine.infer_image(rgb, config, relative_path=relative.as_posix())
            result.image_path = str(path)
            result.timings.io_ms += io_ms
            if result.verdict != "ERROR":
                target = relative
                suffix = 1
                while target.with_suffix(".png").as_posix().casefold() in used_png:
                    suffix += 1
                    target = relative.with_name(f"{relative.stem}_{suffix}{relative.suffix}")
                used_png.add(target.with_suffix(".png").as_posix().casefold())
                _render(output, target, rgb, result, heat, config)
        results.append(result)
        if progress_callback:
            progress_callback(i, len(paths), result)
    summary = BatchRunSummary(
        str(output), len(results), sum(r.verdict == "OK" for r in results),
        sum(r.verdict == "NG" for r in results), sum(r.verdict == "ERROR" for r in results),
        sum(r.defect_count for r in results), timing_stats(results), results,
        *(str(logs / name) for name in ("results.json", "summary.csv", "defects.csv", "inference.log")),
        config.to_dict(), get_device_info(),
    )
    write_logs(summary)
    return summary
