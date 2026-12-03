# 將檢測結果整理成 JSON、CSV 和可供查閱的文字日誌。
"""Machine-readable and human-readable batch output."""

import csv
from dataclasses import fields
import json
from pathlib import Path

import numpy as np

from .schemas import BatchRunSummary, DefectItem, TimingBreakdown


# 排除推論錯誤的影像，再分別彙整整批、OK 與 NG 的耗時。
def timing_stats(results):
    def describe(values):
        if not values:
            return dict(mean=0., p50=0., p95=0.)
        return dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                    p95=float(np.percentile(values, 95)))

    valid = [r for r in results if r.verdict != "ERROR"]
    stats = {}
    for field in fields(TimingBreakdown):
        key = field.name
        groups = {name: describe([getattr(r.timings, key) for r in valid if r.verdict == name])
                  for name in ("OK", "NG")}
        stats[key] = dict(describe([getattr(r.timings, key) for r in valid]),
                          ok_mean=groups["OK"]["mean"], ng_mean=groups["NG"]["mean"])
    total = stats["total_infer_ms"]
    return dict(stats, **total, fps=1000 / total["mean"] if total["mean"] else 0.)


# 每張影像寫一筆摘要，每個瑕疵另外寫一筆明細，方便後續比對。
def write_logs(summary: BatchRunSummary) -> None:
    results = summary.to_dict()
    Path(summary.results_json_path).write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    keys = ["image_path", "relative_path", "verdict", "gate_score", "gate_threshold",
            "predicted_product", "defect_count", "r1_fallback_triggered", "r1_fallback_rescued",
            "fold", "route", "policy", "device", "annotated_image_path", "error"]
    with Path(summary.summary_csv_path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + [f.name for f in fields(TimingBreakdown)])
        writer.writeheader()
        for row in results["results"]:
            writer.writerow({k: row[k] for k in keys} | row["timings"])

    defect_fields = [f.name for f in fields(DefectItem) if f.name != "mask"]
    with Path(summary.defects_csv_path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", *defect_fields])
        writer.writeheader()
        for row in results["results"]:
            for defect in row["defects"]:
                writer.writerow(dict(defect, relative_path=row["relative_path"]))

    with Path(summary.log_path).open("w", encoding="utf-8") as stream:
        print(json.dumps({"config": summary.config, "hardware": summary.hardware}, ensure_ascii=False), file=stream)
        for r in summary.results:
            print(f"{r.timestamp} {r.verdict} {r.relative_path} gate={r.gate_score:.6g} "
                  f"defects={r.defect_count} time_ms={r.timings.total_infer_ms:.2f} {r.error or ''}", file=stream)
        print(f"Total {summary.total_images} | OK {summary.ok_count} | NG {summary.ng_count} "
              f"| ERROR {summary.error_count} | defects {summary.total_defects}", file=stream)
