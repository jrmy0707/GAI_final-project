# CLAP 歌曲與文字歌單：Windows 操作

本次擴充依 `CLAP_Playlist_Gradio_Integration_Spec.md`，沿用既有 Python 專案及 Gradio 服務。核心程式在 `src/music_retrieval/`，不需要 notebook、不訓練模型。原 MERT 24 kHz、5 秒切段、13 層獨立搜尋不變。

## 現有工作區啟動

在 `MERT_Music_Retrieval` 目錄開啟 PowerShell：

```powershell
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m music_retrieval serve --config config.yaml
```

瀏覽器開啟 [本機介面](http://127.0.0.1:7860)。只有一個服務與網址；預設為「相似歌曲搜尋」。切換「歌曲與文字產生歌單」不載入模型，也不會複製或清掉另一分頁的音檔與結果。服務啟動後固定使用當時的 ready 索引；更新 `CURRENT` 後須重啟服務。`ui.default_tab: clap_playlist` 可更改起始分頁，預設為 `mert_search`。

本機的 MERT 與 CLAP 均已完成全量索引，各 7,996 首；不用再建 embedding。模型及資料放置位置維持 YAML 設定，相對路徑以 YAML 所在目錄為準。

## CLAP 操作

1. 在 CLAP 分頁上傳參考原檔 WAV／MP3／FLAC。顯示來源長度、波形、原檔試聽與選段範圍。
2. 長檔可用秒數或滑桿指定起點，取連續至多 30 秒；短檔使用完整音訊。「預覽 CLAP 選段」不呼叫模型。
3. 輸入文字需求。`auto` 有漢字時走本機中文翻譯，否則英文直通；亦可明確選 `zh`／`en`。中英混合含漢字預設整段翻譯。
4. 可先按「準備英文描述」檢查英文，或直接「產生歌單」自動準備。實際使用的英文與 CLAP 輸入一致，可自行修改；修改後需重新產生。
5. 調整文字影響與歌單首數即從同一查詢的完整候選分數重排，不呼叫任何模型。0 偏向參考音樂，1 偏向文字；兩端仍要求有效音樂與文字。
6. 試聽候選，展開進階表查看兩項 cosine、z-score 與融合分數，再「匯出歌單」。

CLAP 英文最多 256 tokens（含 special tokens），亦受 checkpoint 本身限制。中文來源上限 512 tokens，翻譯 `do_sample=false, num_beams=4, max_new_tokens=128`；達生成上限會報錯，不默默截斷。輸入正規化只做 NFC、換行統一及頭尾空白修剪。翻譯可能誤譯音樂術語，請檢查並手改有效英文。翻譯不可用時英文直通、手動英文仍可使用；不會把失敗的中文當英文送入 CLAP。

修改原文／語言會清掉舊翻譯、手動英文與結果，保留音訊向量；修改英文只使文字特徵與結果失效；換音檔／改選段保留仍有效的英文與文字向量。舊工作不能覆蓋較新的輸入。失效結果不能匯出。若分析時只改權重／首數，完成時採用最新有效值。

候選是 FMA 提供的約 30 秒片段。文字是語意引導，無法保證 BPM、人聲排除等硬條件。融合分數可能為負，不是百分比或機率。

## 新機安裝與模型準備

先照 [原 Windows 安裝指南](setup_windows.md) 建立 Python 3.11 環境並選好 CPU／CUDA 的 PyTorch wheel，再安裝更新後依賴及專案：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.\.venv\Scripts\python.exe -m pip check
```

`requirements-lock.txt` 刻意排除 torch，不覆蓋已選好的 wheel；新增 SentencePiece 0.2.0、Sacremoses 0.1.1。固定 Transformers 4.28.1，同時通過真實 MERT、CLAP 與 Marian。不要直接升級 Transformers：曾測得 4.38.2 無法完整載入指定 MERT 權重。

複製 `config.example.yaml` 並設定原音檔及 metadata；範例已有 `clap`、`translation`、`playlist`、`runtime` 區段。舊 YAML 沒有擴充區段時仍可使用 MERT，CLAP 顯示未設定。

首次準備需連網，移除 `HF_HUB_OFFLINE` 後執行：

```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m music_retrieval doctor --config config.yaml --backend all --report logs/doctor-all.json
.\.venv\Scripts\python.exe -m music_retrieval prepare-model --config config.yaml --backend clap
.\.venv\Scripts\python.exe -m music_retrieval prepare-model --config config.yaml --backend translator
.\.venv\Scripts\python.exe -m music_retrieval smoke-test --config config.yaml --backend all --audio ../archive/fma_small/fma_small/000/000002.mp3 --report logs/smoke-all.json
```

兩模型分別保存完整 commit SHA、processor／tokenizer 與檔案 hash；推論只從本機固定快照載入。快照完整時可離線再次執行擴充 `prepare-model`。MERT 沿用原模型鎖。已驗證的修訂：

| Backend | 模型 | revision |
| --- | --- | --- |
| MERT | `m-a-p/MERT-v1-95M` | `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` |
| CLAP | `laion/larger_clap_music` | `a0b4534a14f58e20944452dff00a22a06ce629d1` |
| 翻譯 | `Helsinki-NLP/opus-mt-zh-en` | `cf109095479db38d6df799875e34039d4938aaa6` |

本機曾遇 Hugging Face 大型連續下載停滯。需要時設 `$env:MERT_HF_RANGE_DOWNLOAD = "1"` 再執行 CLAP／translator 的 `prepare-model`，會用 2 MiB HTTP Range、最多 8 條連線續傳官方相同權重，檢查區塊範圍、長度與官方 LFS SHA256，完整驗證才發布；未轉換模型。區塊留在各模型的 `range_parts`，一般查詢快取清除不影響它們。已完成快照直接重用，不重下載。此為選用傳輸方式；普通網路預設使用 Hugging Face 官方下載器。

## 獨立建庫與續跑

新資料或新環境先驗證 20 首，成功後再移除 limit：

```powershell
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --backend clap --limit 20
.\.venv\Scripts\python.exe -m music_retrieval validate-index --config config.yaml --backend clap
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --backend clap
```

CLAP 自行讀取 Small metadata，涵蓋原 train／validation／test，沒有 MERT 預篩。使用原始解碼波形直接轉 48 kHz，最多 30 秒，每 480,000 樣本切窗；極短尾窗保留且不合併。官方 `repeatpad` 及 `rand_trunc` 接受至多 10 秒視窗，不進入隨機裁切路徑。每窗的 512 維 projected audio embedding 先 L2，按原有效樣本數加權平均，再 L2。文字使用同一 checkpoint 的 projected text embedding。

獨立路徑是 `data/clap_indexes/clap_<build_id>`，包含自己的 checkpoint、失敗紀錄、ready manifest 與 `CURRENT`。不中途發布、不覆寫舊版；MERT loader 與 CLAP loader 互相拒絕另一種索引。中斷後用開頭印出的 build ID：

```powershell
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --backend clap --resume 20261207T173155_79556365
# 只有想重試既有失敗音檔時才加：--retry-failed
```

來源 hash、特徵定義或檢查點不一致時重新計算或拒絕不相容續跑。省略 limit 沿用原工作範圍。對 ready 版本續跑會分叉新版本。單檔錯誤可記錄後繼續；OOM／模型錯誤停止工作並保留檢查點。翻譯 backend 不建立音訊索引。

## CLI 歌單、快取與資源

```powershell
.\.venv\Scripts\python.exe -m music_retrieval playlist --config config.yaml --audio ../archive/fma_small/fma_small/000/000002.mp3 --text "柔和電子音色，適合夜晚放鬆" --language auto --text-weight 0.5 --size 10 --output data/evaluations/playlist.json
# 可選：--english-text "soft electronic music for relaxing at night"
# 可選：--exclude-track-ids 2 6；--index 指向特定 CLAP ready 版本
.\.venv\Scripts\python.exe -m music_retrieval clear-query-cache --config config.yaml --backend clap
.\.venv\Scripts\python.exe -m music_retrieval clear-query-cache --config config.yaml --backend translator
```

MERT 原命令維持省略 `--backend` 的行為；`doctor`／`prepare-model`／`smoke-test`／`clear-query-cache` 支援 `all`，各 backend 錯誤各自列出；建庫與索引校驗需明確 `mert` 或 `clap`。CLAP／翻譯快取只清除自身已知產物，不動來源、模型、索引及評估匯出。使用前停止進行中的 UI 工作。擴充路徑若與受保護資料或 MERT 特徵目錄重疊會拒絕設定。

模型 lazy load，只有真正需要推論時載入；翻譯固定 CPU，共用鎖保護搬移及推論。同一程序最多一個音訊模型常駐 CUDA；另一個退回 CPU，NumPy 重排不搬模型。CPU 主記憶體仍可能同時保留兩個音訊模型與翻譯模型。`config.cpu.yaml` 將兩個音訊 backend 設 CPU；本次 CPU 實測是在同一 CUDA wheel 上執行，原生 CPU wheel 另待驗證。

## 測試命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$env:CLAP_RUN_INTEGRATION = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest -q -m clap tests/test_integration_clap.py
Remove-Item Env:CLAP_RUN_INTEGRATION
```

預設測試不下載模型，控制流程明確使用測試替身；opt-in 整合測試使用真實 FMA、真實模型及本機 ready CLAP 索引。兩者的結果分開記錄。原 MERT opt-in 測試仍保留。
