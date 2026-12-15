# DinoYolo　｜　Windows 離線影像檢測

[**下載主程式 ZIP**](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.3.0/DinoYolo-Windows.zip)　·　[**下載 NVIDIA 加速 ZIP**](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.3.0/DinoYolo-NVIDIA-2.3.0.zip)　·　[**線上版共用模型 ZIP**](https://github.com/Clacy2k15/DinoYolo/releases/download/v2.3.0/DinoYolo-models.zip)　·　[版本說明與校驗值](https://github.com/Clacy2k15/DinoYolo/releases/tag/v2.3.0)

適用 **Windows 10 / 11 x64**。主程式已附精簡半精度共用模型（加速版與原版共用，體積減半、精度一致）、Python、CPU 版 PyTorch 與最小必要執行依賴。可從其他電腦下載後複製到離線電腦。

| 電腦 | 在 GitHub 下載 | 要解壓的檔案 |
| --- | --- | --- |
| 一般 CPU | DinoYolo-Windows.zip | 只解壓主程式 |
| 相容 NVIDIA 顯示卡 | 主程式及 DinoYolo-NVIDIA-2.3.0.zip | 只解壓主程式，保留加速 ZIP 原檔 |

## 第一次使用

1. 從上方按鈕或 Releases 的 Assets 下載。GitHub 自動產生的 Source code 只含程式碼，不含離線環境。
2. 在檔案總管對 **DinoYolo-Windows.zip** 選擇「解壓縮全部」。請使用可寫入的短路徑，例如 `C:\DinoYolo`。勿在壓縮檔內直接啟動。
3. 需要 GPU 時，將 **DinoYolo-NVIDIA-2.3.0.zip** 放在 `run_gui.bat` 旁，保留完整檔名與副檔名。若兩個檔案下載到相同資料夾並就地解壓主程式，啟動器也會檢查上一層與上兩層。
4. 雙擊 **run_gui.bat**。啟動器會並行核對並還原模型與環境，完成後立即開啟本機瀏覽器並於背景暖機（頁面上會顯示暖機進度）。請保留命令視窗。若未自動開頁，請使用視窗顯示的完整本機網址，勿對外分享。
5. 沒有加速檔就會使用 CPU。要強制使用 CPU，請雙擊 **run_cpu.bat**。兩種模式皆可使用加速版和原版。後續啟動會沿用 `DinoYolo-models` 中已還原的檔案與快速校驗戳記，幾乎立即開啟。

建議保留 16 GB 系統記憶體與 12 GB 可用磁碟空間。GPU 加速檔使用 CUDA 12.6，支援運算能力 7.5 至 9.x 的相容 NVIDIA 裝置（如 RTX 20／30／40 系列），需相容顯示卡驅動程式。硬體驅動程式與瀏覽器由電腦提供。RTX 50 系列請使用 CPU 或從原始碼執行 `setup_windows.ps1` 的 CUDA 12.8 連網安裝路徑（已支援 PyTorch 與 8 執行緒模型並行下載）。不同設備、精度與取樣可能造成數值差異。

## 檢測與匯出

- **加速版** 是預設，會共用局部特徵及批次分類。**原版** 分別運算主視野與輔助視野，逐頭分類。切換版本會重新暖機，再按「開始檢測」產生新結果。
- 選取或拖放影像，或貼上本機圖片／資料夾的完整路徑。需要時勾選「包含子資料夾」。檔案支援 PNG、JPEG、BMP、TIFF 和 WebP。上傳單檔上限 200 MB，每張影像最多 4,000 萬像素。
- 點選「瑕疵定位」、「異常熱圖」或「架構與耗時」查看結果。使用上一張、下一張、清單或左右鍵切換影像。熱圖依每張影像調整色階。計時含裝置同步，不含暖機、讀圖或匯出。
- **OK** 表示未轉送，**NG** 表示已定位缺陷，**REVIEW** 表示轉送後未定位，建議人工複查。補救轉送保留原本的異常判定。
- 請於下一批檢測或關閉服務前下載結果 ZIP。內含原圖、遮罩、疊圖、熱圖、JSON 與 CSV。離開時請按「關閉服務」，單獨關閉分頁仍會保留服務。

## 常見問題

- **進度慢**　首啟會並行還原模型與執行環境，磁碟與防毒掃描可能影響速度。可查看視窗中的百分比與經過秒數；暖機期間網頁會先行開啟並顯示狀態。
- **校驗失敗**　請核對版本、檔名和發布頁的 SHA-256。使用新的空資料夾完整解壓。請勿混用舊環境或在網路磁碟中啟動。
- **想改用 GPU**　先關閉服務，將相同版本的加速 ZIP 放到啟動器旁，再執行 `run_gui.bat`。首次成功還原之後可將外部加速 ZIP 移至備份位置。
- **原始碼連網模式**　從 GitHub 原始碼執行 `run_gui.bat` 會使用 `setup_windows.ps1`：支援 PyTorch 與 8 執行緒分段並行下載約 658 MB 的半精度壓縮模型，並移除未使用的相依套件。離線使用請選用 Releases 的主程式 ZIP。

本程式使用 DINOv3 及 Ultralytics YOLO。[第三方元件與授權](THIRD_PARTY.md) · [DINOv3 License](DINOv3-LICENSE.md)
