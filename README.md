# DinoYolo

D24 的雙階段瑕疵檢測系統，提供 Windows 上的 Streamlit 圖形介面與 CLI。預設使用 F4、`E2_V2_Full`、`max_class_f1` 與 Stage 1 的 `main` 操作點。

## Windows 快速上手

1. [下載專案 ZIP](https://github.com/Clacy2k15/DinoYolo/archive/refs/heads/main.zip) 並解壓縮，或使用 `git clone https://github.com/Clacy2k15/DinoYolo.git`。
2. 依下方「確認啟動環境」檢查 `uv` 或 Python 3.12，任一項可用即可。
3. 雙擊 `run_gui.bat`。第一次會自動安裝套件並下載預設 F4 與共用編碼器，完成後開啟檢測介面。瀏覽器若未自動開啟，可用啟動視窗顯示的 Local URL。

### 確認啟動環境

從 Windows 開始選單搜尋並開啟 **PowerShell**。先輸入 `uv --version`。如果顯示版本（例如 `uv 0.10.7`），就可以雙擊 `run_gui.bat`。如果電腦缺少 Python 3.12，`uv` 預設會自動下載。

如果 PowerShell 找不到 `uv`，再輸入 `py -3.12 --version`。如果顯示 `Python 3.12.x`（例如 `Python 3.12.10`），就可以雙擊 `run_gui.bat`。如果找不到 `py`，或顯示 `No suitable Python runtime found`，請先安裝下列任一項。

- **安裝 uv**。在 PowerShell 執行 `winget install --id=astral-sh.uv -e`。如果找不到 `winget`，可使用官方頁面的 Windows 安裝方式。 [uv 安裝說明](https://docs.astral.sh/uv/getting-started/installation/)
- **安裝 Python 3.12**。安裝官方 Python Install Manager 後，在新的 PowerShell 執行 `py install 3.12`。如果電腦原有的舊版 `py` 啟動器接管了指令，可改用 `pymanager install 3.12`。 [Python Windows 安裝說明](https://docs.python.org/3/using/windows.html#python-install-manager)

安裝後重新開啟 PowerShell，再執行對應的版本檢查。

### 使用圖形介面

- 選擇「單張影像路徑」、「資料夾批次檢測」或「拖拉上傳影像」，再按該頁的開始檢測按鈕。
- 在結果區查看標註圖、瑕疵明細與推論時間。多張影像可用「選擇檢視影像」下拉選單切換。
- 預設會在 `outputs/` 內建立本次結果資料夾，保存標註圖和 `logs/` 下的 JSON、CSV 與日誌。「自動輸出與 Log 紀錄」提供實際路徑與下載按鈕。

### 關閉 GUI

- **完整關閉**。在側欄點「⏻ 關閉系統」，再點「關閉所有服務並結束程式」。啟動視窗會自動結束，瀏覽器分頁可手動關閉。
- **從啟動視窗關閉**。切回雙擊 `run_gui.bat` 時開啟的命令提示字元視窗，按 `Ctrl+C`。若詢問是否終止批次工作，輸入 `Y` 並按 Enter。
- **釋放 GPU 並保留服務**。在同一個對話框選「僅釋放 GPU（保留服務）」，即可釋放模型占用的 GPU 記憶體，之後可回到 GUI 繼續檢測。

### D24 四條推論路線

Stage 1 判為 NG 後，Stage 2 會依選定路線定位並分類瑕疵。四條路線的差異在於 YOLO 分割分支數，以及是否用 RefinerV2 精修遮罩。

| 路線 | YOLO 分割分支 | 遮罩處理 |
| --- | --- | --- |
| `E2_V2_Full`（預設） | 4 個 | RefinerV2 精修，搭配推論時對稱增強（SymTTA） |
| `B1_V2_Refiner` | 3 個 | RefinerV2 精修 |
| `E2_AB_Ref` | 4 個 | 直接使用共識遮罩，作為 E2 基準 |
| `B1_AB_Ref` | 3 個 | 直接使用共識遮罩，作為 B1 基準 |

每折權重包都支援四條路線。安裝預設 F4 後，就能在 GUI 側欄的「推論路線」直接切換。

### 權重與硬體

權重從 GitHub Release 下載並逐檔核對 SHA-256。首次下載 F4 與共用編碼器約需 1.2 GB。需要其他折別時，在側欄展開「下載折別」，勾選並按「下載選取的折別」。下載完成後可在「模型折別」選用。已安裝的環境和可用折別可離線重用。 [權重 Release](https://github.com/Clacy2k15/DinoYolo/releases/tag/weights-d24-v1)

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
