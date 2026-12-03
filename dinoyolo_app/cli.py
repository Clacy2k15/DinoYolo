# 命令列入口，支援檢測單張影像、批次掃描資料夾與列出可用折別。
"""Inspect an image or folder with the offline Dinoyolo pipeline."""

import argparse
from pathlib import Path

from .engine import DinoyoloEngine, list_available_folds
from .fetch_weights import CAPS, POLICIES, ROUTES
from .pipeline import run_batch
from .schemas import InferenceConfig


# 把命令列選項轉成共用推論設定，模型與成果格式和圖形介面共用。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Image file or directory")
    parser.add_argument("--weights-dir", default="weights/deploy", type=Path)
    parser.add_argument("--list-folds", action="store_true")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--route", choices=ROUTES, default=ROUTES[0])
    parser.add_argument("--policy", choices=POLICIES, default=POLICIES[0])
    parser.add_argument("--stage1-cap", choices=CAPS, default=CAPS[0])
    parser.add_argument("--stage1-threshold-override", type=float)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overlay-mode", choices=("both", "bbox", "mask"), default="both")
    parser.add_argument("--mask-alpha", type=float, default=0.38)
    parser.add_argument("--no-footer-coords", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--save-heatmap", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--include-ground-truth", action="store_true")
    args = parser.parse_args()
    if args.list_folds:
        import json
        print(json.dumps(list_available_folds(args.weights_dir), ensure_ascii=False, indent=2))
        return 0
    if args.input is None:
        parser.error("an image or directory is required")
    if not 0 <= args.mask_alpha <= 1:
        parser.error("--mask-alpha must be between 0 and 1")
    config = InferenceConfig(
        fold=args.fold, route=args.route, policy=args.policy, stage1_cap=args.stage1_cap,
        stage1_threshold_override=args.stage1_threshold_override, device=args.device,
        warmup=not args.no_warmup, overlay_mode=args.overlay_mode, mask_alpha=args.mask_alpha,
        show_footer_coords=not args.no_footer_coords, save_masks=args.save_masks,
        save_heatmap=args.save_heatmap,
    )

    def progress(index, total, result):
        print(f"[{index}/{total}] {result.verdict} {result.relative_path} "
              f"({result.defect_count} defects, {result.timings.total_infer_ms:.1f} ms)", flush=True)

    try:
        engine = DinoyoloEngine(args.weights_dir, config.fold, config.device, config.warmup)
        try:
            summary = run_batch(engine, args.input, args.output_dir, config, progress,
                                recursive=args.recursive, exclude_dirs=() if args.include_ground_truth
                                else ("ground_truth",))
        finally:
            engine.close()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Inference failed: {exc}\n")
    print(summary.output_dir)
    return int(summary.error_count > 0)


if __name__ == "__main__":
    raise SystemExit(main())
