# DinoYolo

D24 的雙階段瑕疵檢測系統，提供 Windows 上的 Streamlit 圖形介面與 CLI。預設使用 F4、`E2_V2_Full`、`max_class_f1` 與 Stage 1 的 `main` 操作點。

## Windows 快速上手

1. [下載專案 ZIP](https://github.com/Clacy2k15/DinoYolo/archive/refs/heads/main.zip) 並解壓縮，或使用 `git clone https://github.com/Clacy2k15/DinoYolo.git`。
2. 在含有 `run_gui.bat` 的資料夾開啟 PowerShell。請先備妥 `uv`，或有 `py` 啟動器的 Python 3.12。首次執行以下兩行會下載套件、共用編碼器與 F4 權重。

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
   .\.venv-infer\Scripts\python.exe -m dinoyolo_app.fetch_weights --folds 4
   ```

3. 雙擊 `run_gui.bat`。瀏覽器若未自動開啟，可用啟動視窗顯示的 Local URL。

### 使用圖形介面

- 選擇「單張影像路徑」、「資料夾批次檢測」或「拖拉上傳影像」，再按該頁的開始檢測按鈕。
- 在結果區查看標註圖、瑕疵明細與推論時間。多張影像可用「選擇檢視影像」下拉選單切換。
- 預設會在 `outputs/` 內建立本次結果資料夾，保存標註圖和 `logs/` 下的 JSON、CSV 與日誌。「自動輸出與 Log 紀錄」提供實際路徑與下載按鈕。
- 用完可在側欄選「關閉系統」→「關閉所有服務並結束程式」，或在啟動視窗按 `Ctrl+C`。

### 權重與硬體

權重從 GitHub Release 下載並逐檔核對 SHA-256。首次下載 F4 與共用編碼器約需 1.2 GB。需要其他折別時，把 `--folds 4` 改為所需折別，或使用 `--all-folds`。安裝及下載完成後可離線執行。 [權重 Release](https://github.com/Clacy2k15/DinoYolo/releases/tag/weights-d24-v1)

安裝腳本依 NVIDIA GPU 的偵測結果選擇 PyTorch。可傳入 `-Device cpu` 安裝 CPU 版，或用 `-Device cuda` 要求 CUDA 可用。介面預設自動選擇運算裝置，也可於側欄手動選擇。

推論會在支援 BF16 的 CUDA GPU 上使用 BF16。在其他 CUDA GPU 上採用 FP16，Arm A/B 解碼器使用 FP32 避免注意力累加溢位。CPU 使用 FP32。

## 使用 CLI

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
