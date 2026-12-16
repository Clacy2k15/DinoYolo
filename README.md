# DinoYolo　｜　工業影像瑕疵檢測

[**下載 Windows 一鍵版**](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.4.2/DinoYolo-Windows.zip)　·　[版本說明與校驗值](https://github.com/Clacy2k15/DinoYolo/releases/tag/v2.4.2)　·　[共用模型 ZIP（658 MB）](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.3.0/DinoYolo-models.zip)

在本機檢測一張或整批產品影像。輸入可用上傳、拖放、圖片路徑或資料夾路徑，模型只使用影像像素判斷缺陷。介面提供兩種推論方式。

| 版本 | 使用情境 | 計算方式 |
| --- | --- | --- |
| **最終版** | 預設，日常檢測 | 共用局部特徵、減少切片傳輸、批次分類 |
| **未優化版** | 完整流程對照 | 分開計算主視野及輔助視野，逐頭分類 |

## Windows 10 / 11 x64

1. 下載 Windows 一鍵版（`DinoYolo-Windows.zip`，約 230 KB），完整解壓到可寫入的短路徑，例如 `C:\DinoYolo`。避免在壓縮檔、網路磁碟或受管制目錄中執行。
2. 雙擊 **run_gui.bat** 並保留命令視窗。首次啟動會連網**並行**準備 Python 3.12、PyTorch、最小必要依賴與 8 執行緒分段下載精簡半精度共用模型（約 658 MB）。無須手動安裝 Python、Git、uv 或 CUDA Toolkit。
3. 準備完成後會立即開啟瀏覽器，模型將於背景完成暖機（頁面顯示進度）；**暖機期間即可提前選取圖片或貼上路徑**。若未開啟，請複製命令視窗顯示的完整本機網址。網址僅供本次工作階段使用，請勿分享。
4. 選擇「上傳影像」，或在「本機路徑」貼上含磁碟機代號的圖片或資料夾路徑。支援檔案總管複製的雙引號路徑。可勾選「包含子資料夾」。按「開始檢測」。批次中遇到損壞影像會自動略過並保留其餘成功結果。
5. 使用狀態篩選（全部／檢出缺陷／正常／待複查）、清單、上一張／下一張按鈕或鍵盤左右鍵瀏覽結果；於原圖與定位圖／熱圖可滾輪同步縮放、拖曳平移，或點擊下方缺陷列自動聚焦微小瑕疵。左側「批次結果」同步顯示總耗時、平均耗時與每秒處理張數。切換模型會先釋放上一個模型並暖機，再按「開始檢測」產生新結果。
6. 下一批檢測或關閉服務前，請先下載整批 ZIP。按右上角「關閉服務」並確認，等待目前影像處理完畢即可結束服務。直接關閉瀏覽器分頁仍會保留服務，也可在命令視窗按 Ctrl+C。

### 環境與模型快取

啟動器會在旁邊建立 **DinoYolo-models** 資料夾，存放 Python、虛擬環境、套件快取與共用模型。兩個版本共用約 **658 MB（壓縮）／806 MB（解壓）** 的半精度權重（經驗證與原 FP32 權重推論結果一致），並於校驗通過後建立快速戳記，後續啟動無須重複全檔雜湊即可秒開網頁。也可以把上方的 `DinoYolo-models.zip` 預先放在啟動器旁供首次安裝使用。

建議保留至少 12 GB 可用磁碟空間及 16 GB 系統記憶體，大批影像需要額外暫存空間。首次啟動需要可連線到 GitHub、PyPI 與 PyTorch 下載站。模型下載支援**跨次斷點續傳**，中斷重啟可直接接續未完成分塊。其他電腦如需節省模型下載，可事先複製 `DinoYolo-models\models` 或 `DinoYolo-models.zip`。

建議更新 NVIDIA 驅動程式。支援的 NVIDIA GPU 會優先使用 CUDA（RTX 20／30／40 使用 CUDA 12.6，RTX 50 使用 CUDA 12.8），其他裝置可用 CPU。若顯存不足或要強制使用 CPU，請雙擊 **run_cpu.bat**。CPU 暖機及單張檢測可能需要數分鐘。不同硬體與運算精度可能產生數值或遮罩邊界差異。若出現 DLL 載入錯誤，請檢查 Windows 更新與 Microsoft Visual C++ x64 執行階段。

## 檢視與匯出

- **瑕疵定位** 與 **異常熱圖** 共用原圖與檢測圖尺寸。熱圖依每張影像調整色階，適合比較同一張影像內的區域。
- **架構與耗時** 顯示目前影像的推論流程、各步驟實測毫秒數和占比。未執行的步驟標示略過。計時包含裝置同步，排除載入、暖機、讀圖、匯出和瀏覽器繪製。
- 可上傳 PNG、JPEG、BMP、TIFF、WebP，每檔上限 200 MB，每張影像最多 4,000 萬像素。多頁影像採第一張。資料夾掃描會排除常見的標註及遮罩子資料夾。
- **OK** 表示未轉送，**NG** 表示已定位至少一個缺陷，**REVIEW** 表示有轉送但未定位，建議人工複查。補救轉送保留原本的異常判定。
- ZIP 包含原圖、原尺寸遮罩、疊圖、熱圖、JSON 及 CSV。JSON 的 `timing_ms` 記錄各步驟耗時。座標原點在左上角，右與下邊界不含。分享 ZIP 前請確認影像權限。

## 命令列

在已準備的 Python 環境中，輸出資料夾須尚未存在。

```powershell
python assets.py
python studio.py --model fast --input samples --out outputs/fast
python studio.py --model original --input samples --out outputs/original
```

本程式使用 DINOv3 及 Ultralytics YOLO。[第三方元件與授權](THIRD_PARTY.md) · [DINOv3 License](DINOv3-LICENSE.md)。發布檔未附訓練集、測試集或使用者影像。
