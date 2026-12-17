# CLAP 擴充實測紀錄

> **2026-12-16 品質診斷補充：** 本頁的成功結果代表執行、格式與一致性通過，不能視為推薦品質驗收。目前固定的 `laion/larger_clap_music` checkpoint 在四個不同音樂描述上，文字向量 cosine 為 0.999009–0.999474，且純文字搜尋的前 10 首候選集合完全相同。另抽樣不同歌曲的音訊向量 cosine 中位數為 0.959745。已發現明顯語意區辨問題；詳細實測見 [品質診斷紀錄](clap_quality_diagnosis_20261216.json)。原模型、索引、特徵定義與權重尚未更動。

實測日期：2026-12-07，Asia/Taipei。環境為本機 Windows build 26300、Python 3.11.16、RTX 3060 Ti 8 GB、PyTorch 2.6.0+cu124、Transformers 4.28.1、Gradio 5.49.1，另新增 SentencePiece 0.2.0／Sacremoses 0.1.1。完整數值、模型 loading info、CPU smoke、GPU 實際參數位置與校驗值保存在 [JSON 紀錄](clap_validation_20261207.json)。原 MERT 驗收文件保留。

## 實際結果

| 項目 | 結果 |
| --- | --- |
| 完整回歸測試 | **105 passed、2 skipped**，12.37 秒；跳過的是預設需 opt-in 的真實模型測試 |
| 真實 CLAP／FMA 整合 | 另啟用後 **1 passed**，7.44 秒，使用完整 7,996 首 ready 索引 |
| 原真實 MERT 整合 | 另啟用後 **1 passed**，10.23 秒；此項輸入為合成 stereo MP3，另有以下真實 FMA 回歸 |
| 真實 FMA 的 MERT 回歸 | 原 13 層向量最大絕對差 **0.0**；全部 13 層各前 5 首 ID 與分數一致；CLAP 搬移後再推論最大差仍 **0.0** |
| MERT 索引保護 | `CURRENT` 仍為 `index_20261129T161547_299c53a3`，原 manifest SHA256 完全相同 |
| CLAP 真實 projected 輸出 | audio／text 官方方法皆回傳 Tensor `[1,512]`；模型 loading info 全空，無缺少／多餘權重 |
| CLAP 可重現性 | processor 重複結果完全相同；CUDA 與 CPU 各自重複推論最大差 **0.0**；相容性探針 CPU／CUDA cosine **1.0** |
| CLAP 建庫與查詢一致 | 同一真實 FMA 音檔、同選段、自我 cosine **1.0**，門檻維持 0.9999 |
| 首數／權重重排 | 權重 0、0.5、1，各配 5、10、30 首，額外模型 forward **0**，query ID 保留、無重複 ID |
| 真實中斷續跑 | 20 首工作完成 5 首後中斷；續跑重用 **5**、處理 **15**、新增音訊 forwards **45**；前 5 份檢查點時間戳不變；在獨立驗收目錄進行 |
| 路徑／loader 保護 | MERT 與 CLAP 互拒另一 backend 索引；CLAP `--output` 不能指向原 MERT 索引；相依設定不符拒絕續跑 |
| 品質檢查與相依 | Ruff check、format check、pip check 通過；沒有升級原數值依賴 |

預設測試涵蓋 population z-score、標準差退化、端點、同分、極短尾窗、原始 44.1 kHz 的高頻不經 MERT 24 kHz、樣本四捨五入、中文路徑、檢查點損壞／來源變更／重試、文字 special tokens、翻譯來源與輸出上限、慢速翻譯競爭、過期結果不可匯出、兩分頁狀態隔離、選擇性快取、依賴缺失以及官方下載 bytes／SHA256 保護。控制流程測試明確使用替身；表中的模型數值來自另外的真實測試。

## 20 首與完整建庫

先完成真實 20 首 `clap_20261207T171903_386ea25c`：20 成功、0 失敗；再建立全量工作 `clap_20261207T173155_79556365`。後者於 17:31:55 開始、18:24:47 完成，manifest 區間約 **52 分 52 秒**；自行讀取全部 8,000 首 Small 候選，沒有使用 MERT 成功清單或排名篩選。

完整 ready 向量為 `[7996,512]`、float32，L2 範數範圍 `0.9999998808–1.0000001192`，所有值有限。向量／ID／CSV／失敗紀錄的 checksums、列數與 ID 對應校驗通過。CLAP `CURRENT` 已切到此完整版本，介面重啟後實際顯示 7,996 首。

4 首排除：`099134.mp3`、`108925.mp3`、`133297.mp3` 無法由 SoundFile 或 FFmpeg 解碼；`107535.mp3` 去除直流後 RMS 過低。原始檔案未刪除，原因在該版本 `failures.jsonl`。這些結果由 CLAP 獨立處理得出，恰與 MERT 無效檔一致。

CLAP 音訊特徵 hash：`8c593588fccae79cd0871afcc2143dde1fea48ca2f710c41438922326eb40ca3`。MERT 原特徵 hash：`a695167b9e661c695ebbde402c2f6e9068d205b7b85f41712301092d2c36ca62`。

## 真實單 GPU 與翻譯

逐一檢查模型實際參數的 `is_cuda`，不是只讀 UI 標籤：

| 階段 | MERT | CLAP | 程序 CUDA allocated bytes |
| --- | --- | --- | ---: |
| MERT 推論 | CUDA | 未載入 | 405,143,040 |
| CLAP 推論 | CPU | CUDA | 805,084,160 |
| 再次 MERT | CUDA | CPU | 405,798,400 |

這是探針各階段後的 PyTorch 配置量，並非全系統 GPU 用量或推論峰值；每次檢查最多一個音訊模型含 CUDA 參數。翻譯固定 CPU。模型搬移與推論持有同一把鎖。

本機繁中「柔和的電子音色，節奏緩慢，適合夜晚放鬆。」實際產生 `Soft electronics, slow rhythms, for the night to relax.`。中英混合案例產生 `Slow speed eclectic music, no volcals, for night relief.`，包含術語誤譯與拼字問題，因此保留人工編輯欄位；此測試只證明功能與記錄正確，不代表翻譯品質已驗收。

英文直通案例未呼叫翻譯模型，revision 為 null。繁中／中英混合透過本機 Marian 真實生成；推論時 `HF_HUB_OFFLINE=1`。完整快照的擴充 `prepare-model` 已在離線模式重複成功。

## 瀏覽器與匯出

在同一個 `127.0.0.1:7860` 依序驗證：預設 MERT、原檔上傳與搜尋；切 CLAP 時參考音檔仍空白；另外上傳後自動準備中文的英文並產生歌單；手改英文清掉舊結果；調整首數與權重重新排名；修改原文清掉舊英文、卡片及下載連結；切回 MERT 仍保留原結果。另重啟全量索引，確認兩個分頁各 7,996 首、真實中文歌單 10 首及匯出成功。

UI 的有效英文、來源、選段、權重、首數、索引版本與全部結果欄位，已和同參數 CLI 輸出逐一核對相同。三種匯出各自 HTTP 200，實際 payload bytes 與本機檔案相同；CSV 含 BOM、中文、兩項原始分數／校準分數及階段耗時，人工評分欄全部空白。瀏覽器下載工具等待事件曾失效，未宣稱已驗證瀏覽器最後「另存／下載資料夾」落地；服務端匯出與下載 API 已驗證。

候選波形與播放控制已顯示，播放按鈕可切為暫停；未進行人工聽感評分。完整中文 CLI 示例為 `data/evaluations/clap_full_zh_20261207.json`，瀏覽器產物與人工評分表亦保存在 `data/evaluations/`，不隨查詢快取清除。

## 實際執行命令

命令在專案目錄執行；真實測試設定 `PYTHONUTF8=1`、`HF_HUB_OFFLINE=1`，CPU 執行緒設 OMP／MKL 各 4。

```powershell
.\.venv\Scripts\python.exe -m music_retrieval doctor --config config.yaml --backend all --report logs/doctor-all-extension-final.json
.\.venv\Scripts\python.exe -m music_retrieval smoke-test --config config.yaml --backend all --audio ../archive/fma_small/fma_small/000/000002.mp3 --report logs/smoke-all-extension.json
.\.venv\Scripts\python.exe -m music_retrieval smoke-test --config config.cpu.yaml --backend clap --audio ../archive/fma_small/fma_small/000/000002.mp3 --report logs/clap-smoke-cpu-extension.json
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --backend clap --limit 20
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --backend clap
.\.venv\Scripts\python.exe -m music_retrieval validate-index --config config.yaml --backend clap
.\.venv\Scripts\python.exe -m pytest -q --junitxml=logs/pytest-all-extension-final.xml
$env:CLAP_RUN_INTEGRATION = "1"
.\.venv\Scripts\python.exe -m pytest -q -m clap tests/test_integration_clap.py --junitxml=logs/pytest-clap-real-final.xml
$env:MERT_RUN_INTEGRATION = "1"
.\.venv\Scripts\python.exe -m pytest -q -m mert tests/test_integration_mert.py --junitxml=logs/pytest-mert-real-final.xml
```

Windows 執行沙箱會限制 asyncio 的本機 socketpair，UI 測試曾卡在建立 Gradio event loop；已取得本機 socket 執行權限後整套通過，未修改演算法規避。setuptools 亦曾受沙箱虛擬路徑中的大括號影響；在正常本機環境成功重新執行 editable 安裝。第三方套件仍有 `weight_norm`／importlib-resources 棄用警告，測試無失敗。

## 尚未驗證

原生 CPU-only PyTorch wheel、其他 GPU／其他 Windows 電腦、真實 OOM 後恢復、長時間多人使用壓力測試、人工歌曲符合度與翻譯品質，以及瀏覽器下載的最終儲存位置。僅在這台 RTX 3060 Ti／同一 CUDA wheel 的 CPU 與 CUDA 路徑實測；不把結構正確或自我檢索等同推薦品質。

啟動及資料重建指南見 [CLAP Windows 操作](clap_setup_windows.md)，實作變更見 [變更紀錄](clap_changes.md)。
