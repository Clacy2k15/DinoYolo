# GUI、CLI 和 Colab 共用的推論選項、逐張結果與批次摘要。
from dataclasses import dataclass, field, asdict, fields
from typing import Literal, Optional
import numpy as np

RouteName = Literal["E2_V2_Full", "B1_V2_Refiner", "E2_AB_Ref", "B1_AB_Ref"]
PolicyName = Literal["max_class_f1", "d10_fp_cap"]
Stage1CapName = Literal["main", "0.005", "0.01", "0.02"]
OverlayMode = Literal["both", "bbox", "mask"]

# 將兩階段耗時分開記錄。Stage 1 放行的影像沒有 Stage 2 耗時。
@dataclass
class TimingBreakdown:
    io_ms: float = 0.0                  # 影像讀檔與 RGB 轉換
    s1_encoder_ms: float = 0.0          # Stage 1: DINOv3 ViT-B/16 編碼
    s1_gate_ms: float = 0.0             # Stage 1: Arm A Decoder + D12 Head + G1 Fusion
    stage1_ms: float = 0.0              # Stage 1 合計 (= s1_encoder_ms + s1_gate_ms)
    s2_route_heat_ms: float = 0.0       # Stage 2.1: 產品路由 (P1/d5_head) + Arm B 熱圖與 4ch 輸入
    s2_yolo_cluster_ms: float = 0.0     # Stage 2.2: YOLO26-Seg (B0_Y1..3 + L1S) + WBF 聚類與前段 IoM
    s2_roi_verifier_ms: float = 0.0     # Stage 2.3: ROIv2 特徵 + 12 維物理驗證器 + 投票/門檻/R1 篩選
    s2_refiner_v2_ms: float = 0.0       # Stage 2.4: 8ch RefinerV2 + SymTTA 遮罩精修 (非精修路線=0)
    s2_post_classify_ms: float = 0.0    # Stage 2.5: Post-IoM 保護 + 重分類 beta 混合與座標整理
    stage2_total_ms: float = 0.0        # Stage 2 合計 (OK 早退時為 0.0)
    total_infer_ms: float = 0.0         # 純模型推論合計 (= stage1_ms + stage2_total_ms)
    render_save_ms: float = 0.0         # 繪製標註與存檔耗時

    def to_dict(self) -> dict:
        return asdict(self)

# 瑕疵結果包含原圖座標、分數、分類、投票數與遮罩。
@dataclass
class DefectItem:
    defect_id: int                      # 1-based 瑕疵編號
    class_id: int                       # 0..68
    class_name: str                     # 例: "bottle/broken_large"
    defect_type: str                    # 例: "broken_large"
    det_confidence: float               # 定位/驗證器融合信心度 [0, 1]
    cls_confidence: float               # 分類混合機率 [0, 1]
    votes: int                          # 支持成員數 (例: 3)
    total_members: int                  # 總成員數 (E2=4, B1=3)
    bbox_xyxy: list[int]                # [x1, y1, x2, y2] 原圖像素座標
    bbox_xywh: list[int]                # [x, y, w, h]
    center_xy: list[float]              # [cx, cy]
    mask_area_px: int                   # 遮罩像素面積
    mask_area_ratio: float              # 遮罩面積佔整張影像比例
    mask: Optional[np.ndarray] = field(default=None, repr=False)  # bool (H, W)，to_dict() 時排除

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "mask"}

# 集中保存折別、推論路線、操作點和輸出選項。
@dataclass
class InferenceConfig:
    fold: int = 4
    route: RouteName = "E2_V2_Full"
    policy: PolicyName = "max_class_f1"
    stage1_cap: Stage1CapName = "main"
    stage1_threshold_override: Optional[float] = None
    overlay_mode: OverlayMode = "both"
    mask_alpha: float = 0.38
    show_footer_coords: bool = True
    save_masks: bool = False
    save_heatmap: bool = False
    device: Literal["auto", "cuda", "cpu"] = "auto"
    warmup: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class InferenceResult:
    image_path: str
    relative_path: str
    image_size_hw: list[int]            # [H, W]
    verdict: Literal["OK", "NG", "ERROR"]
    gate_score: float
    gate_threshold: float
    stage1_cap: str
    predicted_product: Optional[str]    # NG 時由 P1 預測；OK 時可為 None 或 P1 結果
    defect_count: int
    defects: list[DefectItem]
    r1_fallback_triggered: bool
    r1_fallback_rescued: bool
    timings: TimingBreakdown
    fold: int
    route: str
    policy: str
    device: str
    timestamp: str                      # ISO-8601
    annotated_image_path: Optional[str] = None
    mask_paths: list[str] = field(default_factory=list)
    heatmap_path: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {**{f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("defects", "timings")}, "defects": [d.to_dict() for d in self.defects], "timings": self.timings.to_dict()}

@dataclass
class BatchRunSummary:
    output_dir: str
    total_images: int
    ok_count: int
    ng_count: int
    error_count: int
    total_defects: int
    timing_stats: dict                  # 含 mean / p50 / p95 / ok_mean / ng_mean / fps 與各子階段平均
    results: list[InferenceResult]
    results_json_path: str
    summary_csv_path: str
    defects_csv_path: str
    log_path: str
    config: dict
    hardware: dict

    def to_dict(self) -> dict:
        return {**{f.name: getattr(self, f.name) for f in fields(self) if f.name != "results"}, "results": [r.to_dict() for r in self.results]}
