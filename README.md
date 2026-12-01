# DinoYolo

D24 的雙階段瑕疵檢測後端與 Windows CLI。預設使用 F4、`E2_V2_Full`、`max_class_f1` 與 Stage 1 的 `main` 操作點。

## Windows 安裝

```powershell
git clone https://github.com/Clacy2k15/DinoYolo.git
cd DinoYolo
.\setup_windows.ps1
.\.venv-infer\Scripts\python.exe -m dinoyolo_app.fetch_weights --folds 4
```

安裝腳本依 NVIDIA GPU 的偵測結果選擇 PyTorch。可用 `-Device cpu` 安裝 CPU 版，或用 `-Device cuda` 要求 CUDA 可用。權重工具逐檔核對 GitHub Release 提供的 SHA-256。使用 `--all-folds` 下載全部五折。安裝及下載完成後可離線執行。

推論會在支援 BF16 的 CUDA GPU 上使用 BF16。在其他 CUDA GPU 上採用 FP16，Arm A/B 解碼器使用 FP32 避免注意力累加溢位。CPU 使用 FP32。

## 檢測

```powershell
.\.venv-infer\Scripts\python.exe -m dinoyolo_app.cli "C:\images\example.png"
.\.venv-infer\Scripts\python.exe -m dinoyolo_app.cli "C:\images\bottle" --recursive --save-masks --save-heatmap
.\.venv-infer\Scripts\python.exe -m dinoyolo_app.cli --list-folds
```

資料夾檢測保留原始子路徑。遞迴掃描預設略過 `ground_truth`。輸出包括標註圖、JSON、兩份 CSV 和文字日誌。瑕疵純遮罩與異常熱圖可選存。使用 `--help` 查看全部推論與輸出選項。

Stage 1 從影像像素決定 OK 或 NG。NG 送到 Stage 2，由 P1 辨識產品，並輸出瑕疵類別、原圖座標、遮罩、定位及分類信心度。日誌記錄 Stage 1 的編碼與閘門耗時，以及 Stage 2 的五段耗時。

## 模型與依賴

- DINOv3 使用 Meta 的 DINOv3 License。參見 [DINOv3-LICENSE.md](DINOv3-LICENSE.md)。
- Dinomaly2 固定至 D24 使用的版本，由安裝腳本自 GitHub 取得。
- YOLO26-Seg 透過 Ultralytics 套件執行。
