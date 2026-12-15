# DinoYolo　｜　工業影像瑕疵檢測

[**下載 Windows 一鍵版**](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.0.0/DinoYolo-Windows.zip)　·　[版本與模型檔](https://github.com/Clacy2k15/DinoYolo/releases/tag/v2.0.0)

雙階段影像檢測工具。選擇單張或多張影像，檢查缺陷位置與類別，下載原尺寸遮罩、結果疊圖、異常熱圖、JSON 和 CSV。推論使用影像像素，不需要訓練資料、歷史輸出、檔名規則或產品標籤。

| 模型 | 適用情境 | 實作 |
|---|---|---|
| **D542 加速版** | 預設檢測 | 共用局部特徵、減少切片傳輸、提前結束不需要的編碼層、批次分類 |
| **D452 R1 教師** | 原設計對照 | 完整 R1 教師的單圖移植，分別運算主視野與輔助視野，逐頭計算分類與不確定性 |

## Windows 10 / 11 x64

1. 下載上方 **Windows 一鍵版**，完整解壓縮到可寫入的資料夾。不要在壓縮檔中直接執行。
2. 雙擊 **run_gui.bat**，保留開啟的命令視窗。首次連網安裝獨立 Python 3.12、PyTorch、介面相依套件及共用模型，完成後會開啟本機瀏覽器。無須預裝 Python、Git、uv 或 CUDA Toolkit。
3. 選取模型及圖片，按「開始檢測」。切換模型後請再按一次。離開前下載結果 ZIP，最後關閉命令視窗。瀏覽器未開啟時，請開啟視窗顯示的 127.0.0.1 網址。

首次需要存取 GitHub、PyPI 與 PyTorch 下載站。建議保留至少 15 GB 磁碟空間及 16 GB 系統記憶體。模型約 1.57 GB，兩個模型只下載一份。環境與模型快取在使用者的 `%LOCALAPPDATA%\DinoYolo\v2`。若網路中斷，重新啟動即可。也可先從同一版 Release 下載 `DinoYolo-models.zip` 放在 run_gui.bat 旁，啟動器會驗證後解壓縮。

### 運算裝置

- 建議更新 NVIDIA 驅動程式。主要測試環境為 RTX 4070 12 GB、PyTorch 2.10.0 + CUDA 12.6。原生 BF16 裝置使用加速路徑。支援 CUDA 的 Turing 級裝置採用 FP32 相容路徑。
- 無相容 NVIDIA GPU 時，自動選 CPU。CPU 推論可能每張耗時數分鐘。相容模式的精度、隨機取樣及輸出可能與原始 GPU 不同。顯存不足時，可雙擊 `run_cpu.bat` 重新啟動 CPU 模式。
- 在其他電腦重新解壓縮並執行啟動器。請勿複製舊電腦的 Python 環境。公司網路或執行原則可能限制下載與啟動。若出現 DLL 載入錯誤，請檢查 Windows 更新與 Microsoft Visual C++ x64 執行階段。

## 判讀與匯出

| 結果 | 含義 |
|---|---|
| OK | Stage 1 判定正常且 Rescue 未轉送 |
| NG | Stage 2 輸出至少一個缺陷 |
| REVIEW | 影像已轉送但沒有定位結果，請人工複查 |

Stage 1 的 OK / NG 獨立顯示。Rescue 只影響轉送，並不改寫原判定。熱圖依每張影像的相對強度著色，不能跨圖比較顏色。原圖座標以左上角為原點，框為左、上、右、下，右下界不含。輸入依原始像素方向轉 RGB，多頁影像讀取第一張。耗時排除讀取權重、解碼與匯出。結果 ZIP 包含原圖，請留意分享權限。

## 部署規格

兩版使用固定第一組權重。教師採用 R1 主路徑、peak95 轉送、三分支定位投票及 24 頭分類。研究中的折外分數使用不同折的權重與運算批次，不能視為本固定組態的新圖表現。不同硬體與數值精度也可能影響分數及遮罩邊界。

程式與模型分開發布。`assets.py` 核對模型 ZIP 及逐檔 SHA-256。命令列在相依套件就緒後可執行以下指令，輸出資料夾須尚未存在。

```powershell
python assets.py
python studio.py --model D542 --input samples --out outputs/fast
python studio.py --model D452 --input samples --out outputs/teacher
```

DINOv3 使用 Meta 的 [DINOv3 License](DINOv3-LICENSE.md)。YOLO 分割透過 [Ultralytics](https://github.com/ultralytics/ultralytics) 執行。未附訓練集、測試集或使用者影像。
