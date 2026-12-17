# MERT Music Retrieval

2026-12-10 更新介面為「聲音探索室」：深色與薄荷綠主題、桌面左右分區、手機版單欄、排名歌曲卡片及更清楚的進度／下載區。原檔試聽與波形可展開查看；模型、特徵、索引與檢索邏輯不變。樣式集中於 `src/music_retrieval/ui_style.py`，不依賴外部字型或圖片。啟動命令維持相同。

2026-12-07 新增依規格整合的 **CLAP 歌曲＋文字歌單**：同一網址提供「相似歌曲搜尋」及「歌曲與文字產生歌單」兩分頁，預設仍為 MERT。CLAP 已另外完成全部 8,000 首候選建庫，7,996 首有效，向量為 `[7996,512]`。原有 MERT 模型、特徵定義與完整索引保留。

CLAP 分頁可輸入繁體中文或英文，使用本機 `Helsinki-NLP/opus-mt-zh-en` 翻譯，顯示可編輯的實際英文；文字影響 0–1、歌單 5–30 首，只改這兩項直接重排。提供候選試聽及 JSON／BOM CSV／空白評分表匯出。詳見 [CLAP 安裝與操作](docs/clap_setup_windows.md)、[擴充驗收紀錄](docs/clap_validation_20261207.md) 及 [歌單人工評估](docs/clap_evaluation_guide.md)。以下原有 MERT 說明繼續適用；舊命令省略 `--backend` 時仍使用 MERT。

本機 Windows 音樂相似度檢索。使用官方預訓練 `m-a-p/MERT-v1-95M`，保留 hidden states 0–12，各層分別比較；不訓練、不微調。介面為繁體中文 Gradio，僅綁定 `127.0.0.1`。

目前已在本機 Windows、Python 3.11.16、RTX 3060 Ti 驗證真實 MERT 的 CUDA 與 CPU 推論，所有預訓練權重均完整載入。2026-11-29 已完成 `archive/` 中全部 8,000 個 Small 候選：**7,996 首成功、4 首無效音訊排除**，預設已使用完整 ready 索引。真實 20 首、全量自我檢索、候選播放、瀏覽器匯出與真實中斷續跑均已通過。合成音訊與實際 FMA 驗收分開記錄於 [驗證紀錄](docs/validation_results.md)。原始規格書未修改。

## 本機快速執行

此工作區已有獨立 `.venv`、`config.yaml`、完整模型快照及可用的 **7,996 首全量索引**（每首 13 層、每層 768 維）。日常啟動只需：

```powershell
.\.venv\Scripts\python.exe -m music_retrieval serve --config config.yaml
```

目前音檔路徑為 `../archive/fma_small/fma_small`，metadata 為 `../archive/fma_metadata/fma_metadata/tracks.csv`。相對路徑一律以 YAML 所在目錄為準。首次安裝到其他電腦或需要重新建庫時，才執行下面的完整流程；`--limit 20` 只建立小量索引，勿以小量重建取代已有的全量索引。

在本資料夾開啟 PowerShell，不需啟用虛擬環境腳本：

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m music_retrieval doctor --config config.yaml
.\.venv\Scripts\python.exe -m music_retrieval prepare-model --config config.yaml
.\.venv\Scripts\python.exe -m music_retrieval smoke-test --config config.yaml --report logs/smoke.json
.\.venv\Scripts\python.exe -m music_retrieval prepare-data --config config.yaml --limit 20 --check-audio
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --limit 20
.\.venv\Scripts\python.exe -m music_retrieval validate-index --config config.yaml
.\.venv\Scripts\python.exe -m music_retrieval serve --config config.yaml
```

瀏覽器開啟 [本機介面](http://127.0.0.1:7860)。上傳原檔、指定起點、預覽選段、按「分析／搜尋」。長檔固定取連續 30 秒；短檔使用全部。第一次分析完成後切換層數會直接重新排名。畫面顯示實際資料庫筆數與範圍；分數為 cosine，並非百分比。

若缺少資料，doctor 回傳 1，資料或索引命令回傳 2 並說明缺少路徑。這不是模型相容性失敗。新環境安裝、CPU／CUDA 分流與資料下載見 [Windows 安裝指南](docs/setup_windows.md)。

## 全量、續跑與 CLI 查詢

先驗證真實 20 首索引，再移除 limit 建立新的完整工作：

```powershell
.\.venv\Scripts\python.exe -m music_retrieval prepare-data --config config.yaml --check-audio
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml
```

本工作區已完成上述流程。現有完整 build ID 為 `20261129T161547_299c53a3`，向量 shape 為 `[7996,13,768]`，float32；建庫 manifest 區間耗時約 27 分 12 秒。`099134.mp3`、`108925.mp3`、`133297.mp3` 無法由 SoundFile 或 FFmpeg 解碼，`107535.mp3` 近乎無聲；原始檔案保持原位，失敗原因在該版本的 failures.jsonl。若之後替換這些來源檔案，可對此 build ID 續跑並重試失敗項目。

建庫一開始會印出 `build_id`。中斷後使用該 ID；省略 limit 會沿用原工作的範圍，不會將 20 首工作改成全量：

```powershell
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --resume <build_id>
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --resume <build_id> --retry-failed
```

`--resume` 驗證每首來源 hash、特徵版本、shape 與有效值後才重用。已失敗且來源未變者預設保留失敗紀錄；`--retry-failed` 重試這些檔案。來源變動、遺失檔補回與損壞檢查點會重新處理。對已 ready 的版本續跑會建立新版本並重用檢查點，不覆寫舊版 memory-map 檔案。每個候選都須有成功或失敗結果，至少一首成功才可發布。OOM 與模型結構錯誤停止整個工作，保留檢查點。

```powershell
.\.venv\Scripts\python.exe -m music_retrieval query --config config.yaml --audio "D:/我的音樂/example.wav" --start 45 --layer 6 --output data/evaluations/query.json
.\.venv\Scripts\python.exe -m music_retrieval clear-query-cache --config config.yaml
```

查詢同時產生 JSON、UTF-8 BOM CSV 及空白人工評分 CSV。可使用 `--exclude-track-ids 2 6` 排除自我檢索歌曲。`--index` 可指定特定 ready 版本目錄。`build-index --output` 指定另一個索引根目錄時，查詢須在 YAML 更新 index_root，或使用 `--index` 指向該版本。

清除命令只刪除 `query_cache/features/*.npz`、`previews/*.wav`、`candidates/*.wav`，保留模型、原音檔、索引與評估匯出。使用前請停止介面中的工作；下次預覽／分析會重建需要的快取。

## 共用處理與驗證

所有演算法位於 `src/music_retrieval/`。CLI 與 UI 共用解碼、單聲道平均、24 kHz soxr_hq 重取樣、樣本選段、5 秒切段（極短尾段合併）、逐段時間平均、有效長度加權與最後 L2 正規化。搜尋僅做同層 NumPy 內積與穩定排序，不使用曲風改寫排名。

特徵識別包含固定模型 SHA、processor、所有數值處理參數與相關套件／解碼器版本。公開 PyTorch 版本相同時，`+cpu` 與 `+cu124` 本身不造成拒絕；實際裝置仍記錄在檢查點與 manifest。新版公開數值依賴不會被默認為相容。模型快照完整後，推論僅從本機載入。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 明確啟用真實模型整合測試；輸入是合成音訊，不是 FMA。
$env:MERT_RUN_INTEGRATION = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest -q -m mert tests/test_integration_mert.py
Remove-Item Env:MERT_RUN_INTEGRATION
```

離線時可保留 `$env:HF_HUB_OFFLINE = "1"` 再啟動 UI。首次下載前請移除此變數。程式不下載 FMA 音樂、不需要 API key。進一步閱讀 [實作說明](docs/implementation_notes.md)、[人工評估指南](docs/evaluation_guide.md) 與 [驗證紀錄](docs/validation_results.md)。
