# 實際驗證紀錄

## 2026-11-29 FMA 資料到位後的更新

已找到 `archive/fma_small/fma_small` 的 8,000 首音檔與 `archive/fma_metadata/fma_metadata/tracks.csv`，官方 metadata 的 Small 候選也為 8,000 首，缺檔 0。正式與 CPU 設定已指向這些既有路徑，沒有搬移或改寫原始資料。

前 20 首真實 MERT 索引成功 20、失敗 0，shape 為 `[20,13,768]`，ready 驗證通過。Track 2（AWOL / Food）使用實際 29.976583 秒，自我查詢的所有層 cosine 最低為 `0.9999998808`；切換 13 層額外 forward 為 0，5 首結果的相同範圍 WAV 均成功建立。

同一首真實歌曲以 CPU 重新抽特徵，與 CUDA 建庫向量的最低 cosine 為 `0.9999998808`，最大元素差約 `7.75e-7`；CPU 重複推論最大差為 0。另在獨立診斷索引完成 5 首後注入 KeyboardInterrupt，再續跑同一工作，確認重用 5 首、只新算剩餘 15 首，原有檢查點修改時間不變；forward 計數由 30 增至 120，沒有重算先前 5 首。

已用實際瀏覽器操作上傳 Track 2、預覽播放（播放時間前進至 7 秒）、搜尋、layer 12 → 6 切換，以及 JSON／CSV／空白評分表匯出；畫面顯示真正候選與分數。這驗證播放流程，沒有代替使用者的主觀聽感評估。

全量 **8,000 個候選已全部處理，7,996 首成功、4 首排除**；ready 索引 shape 為 `[7996,13,768]`，dtype float32。build ID 為 `20261129T161547_299c53a3`，manifest 建庫區間約 27 分 12 秒，CURRENT 已原子切換至此完整版本，20 首版本仍保留。檔案 checksum、row／ID 對應與全部向量範數驗證通過；全層最大 L2 範數誤差為 `2.3842e-7`。

| 排除音檔 | 實際原因 |
| --- | --- |
| `099134.mp3` | SoundFile 與 FFmpeg 均無法解碼 |
| `107535.mp3` | 去 DC 後 RMS 低於近乎無聲門檻 |
| `108925.mp3` | SoundFile 與 FFmpeg 均無法解碼 |
| `133297.mp3` | SoundFile 與 FFmpeg 均無法解碼 |

以 Track 2 對完整資料庫查詢，top 1 為自己，顯示 cosine 1.0000；全部 13 層的自我 cosine 最低為 `0.9999998808`。相同音檔的 20 首測試特徵快取可直接在全庫重用；13 層重排未載入 MERT、額外 forward 為 0。完整索引 top 5 的試聽 WAV 已建立，JSON／BOM CSV／空白評分表已匯出。完整 Gradio 的首頁與 config 均回應 HTTP 200，實際頁面設定確認顯示「7996 首」及「全部 Small 候選」，share 關閉。

機器可讀完整紀錄見 [fma_validation_20261129.json](fma_validation_20261129.json)。新增原始記錄為 `logs/doctor-fma-20261129.json`、`fma-inventory-20261129.json`、`fma-small20-validation-20261129.json`、`fma-cpu-cuda-validation-20261129.json`、`fma-resume-validation-20261129.json`、`fma-browser-validation-20261129.json`、`fma-full-ui-validation-20261129.json`、`fma-full-validation-20261129.json` 與 `build-full-20261129.*.log`。

目前尚未完成外部歌曲的主觀聽感評估與最佳層比較；原生 CPU wheel、其他硬體，以及真實 OOM／磁碟耗盡也尚未實測。

以下為 2026-11-28 的歷史紀錄，當時缺少 FMA 的限制已由上面的實際資料驗證更新。

日期：2026-11-28，Asia/Taipei。這份紀錄只列實際執行的結果，機器可讀版本見 [validation_results.json](validation_results.json)。

## 環境與模型

- Windows 64 位元，OS build 26200；Python 3.11.16，專案獨立 `.venv`。
- RTX 3060 Ti，8 GB，NVIDIA 驅動 610.88；torch 2.6.0+cu124，CUDA runtime 12.4。
- Transformers 4.28.1、huggingface-hub 0.34.4、NumPy 1.26.4、librosa 0.10.2.post1、SoundFile 0.13.1、soxr 0.5.0.post1、Gradio 5.49.1。完整版本在 requirements-lock.txt。
- FFmpeg 7.1（imageio-ffmpeg 0.6.0 內附 Windows 執行檔），libsndfile 1.2.2。
- 真實模型 SHA：`12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`。processor 摘要見 [model_revision.json](model_revision.json)。
- pip editable 安裝、`pip check`、`ruff check src tests`、`compileall` 通過。

第一次嘗試 Transformers 4.38.2 時，雖可 forward，但位置卷積的兩組權重未完整載入，因此判定失敗並排除。最終版本使用 4.28.1，四項 loading_info 錯誤清單全部為空，沒有修改官方模型計算或使用隨機權重替代。4.28.1 的載入器需要 nnAudio 0.3.3，模型 CQT 仍為 false。

## 測試結果

| 實際執行 | 結果 | 範圍 |
| --- | --- | --- |
| `python -m pytest -q --junitxml=logs/pytest-final.xml` | 54 passed、1 skipped | 音訊／pooling／搜尋／metadata／續跑／錯誤／查詢狀態／UI／HTTP |
| `MERT_RUN_INTEGRATION=1`，CUDA 真實整合測試 | 1 passed | 官方權重、3 個合成雙聲道 MP3、ready 索引與離線 CLI 匯出 |
| `MERT_RUN_INTEGRATION=1`，CPU 真實整合測試 | 1 passed | 同上；在 cu124 wheel 上使用 CPU，OMP／MKL threads=4 |
| 真實 smoke-test：CPU 與 CUDA 各一輪 | 通過 | 各自重複 1 秒非靜音合成波形，13 層、768 維、有限 float32、單位範數 |
| Gradio 實際本機 HTTP 啟動 | 通過 | 首頁與 `/config` 回應 200、queue 啟用、share 關閉，測試後關閉服務 |
| 目前正式 config 的 doctor | exit 1，預期 | 只有 FMA 音檔目錄／tracks.csv 缺少；模型已準備、CUDA／FFmpeg／輸出可寫 |
| 目前正式 config 的建庫／serve | exit 2，預期 | 明確說明缺少資料／ready 索引，沒有發布假索引 |

預設略過的 1 項是需明確啟用的真實模型測試；已另外在兩個裝置各執行通過。完整模型測試沒有把 FakeRuntime 當作真實驗證。UI 控制流程測試使用測試向量，真實模型流程另有獨立整合測試。

整合輸入為 **3 個合成訊號**，實際經 PCM WAV → 44.1 kHz 雙聲道 MP3 編碼，再由正式前處理讀取。長度包括 31.2 秒（使用前 30 秒）、5.1 秒（合併極短尾段）及 0.25 秒。它們只驗證資料流程，不代表真實音樂或 FMA 檢索效果。

- CPU 建庫／查詢最低自我 cosine：`0.9999998212`。
- CUDA 建庫／查詢最低自我 cosine：`0.9999999404`。
- CPU／CUDA 同選段最低跨裝置 cosine：`0.9999999404`；最大元素絕對差約 `8.65e-7`。
- 每輪整合測試真實 forward 14 次；切換全部 13 層增加 0 次；重按同選段分析命中特徵快取。
- 候選預覽為 720000 samples，與實際推論選段逐樣本完全一致。
- 離線 CLI query 使用相同 ready 索引與內容快取，產出真實計算分數的 JSON、BOM CSV 與空白評分表。
- eval=true，hidden states requires_grad=false；同裝置重複 smoke-test 最大差 0。

測試另外涵蓋真實 WAV／MP3／FLAC、中文空白路徑、整數 PCM、聲道平均、FFmpeg 備援、空檔／NaN／直流／靜音／極短音訊、每個樣本恰好使用一次、加權後才正規化、同分排序與排除 ID、損壞檢查點／最終檔 checksum、來源改變、特徵版本拒絕混用、OOM 類型全域停止，以及處理中的舊分析／舊解碼失敗無法覆蓋新上傳。

原始執行紀錄位於 `logs/doctor.json`、`smoke-cpu.json`、`smoke-cuda.json`、`pytest-final.xml`、`pytest-real-cpu.xml`、`pytest-real-cuda.xml`、`pytest-ui.xml`、`integration-cpu.json`、`integration-cuda.json`、`device-comparison.json` 與 `cli-checks.json`。這些本機產物不納入 Git；摘要存於 docs。

## 2026-11-28 當時尚未驗證項目（見上方更新）

- **實際 FMA 索引大小為 0**。工作區沒有 FMA Small 音檔、完整官方 tracks.csv，故尚未完成真實 20 首與 8000 首建庫。整合測試的 3 個合成候選沒有放進正式資料庫。
- 真實 FMA metadata 的端到端對應、真實音樂的自我檢索與候選試聽，待資料到位後執行。多層欄位、缺漏與亂序對應目前使用測試 fixture 驗證。
- 瀏覽器人工操作與實際喇叭播放聽感尚未驗收；目前驗證了實際 Gradio HTTP、事件 callback、選段 WAV 內容及狀態競爭。
- 外部歌曲人工聽感比較、最佳層與檢索品質尚未評估。
- 原生 CPU wheel、其他 GPU／驅動、全量運行時間與資源使用尚未驗證。CPU 模式已在本機 CUDA wheel 通過。
- 沒有刻意耗盡真實 GPU 記憶體或磁碟空間；OOM／全域錯誤分類有注入測試，真實資源耗盡仍未實測。

資料到位後按 README 先執行 prepare-data／20 首 build-index／validate-index，再以該索引中一首相同範圍查詢檢查自我 cosine。小量驗收通過才移除 limit。正式資料不足前沒有音樂品質、GPU 需求或速度結論。
