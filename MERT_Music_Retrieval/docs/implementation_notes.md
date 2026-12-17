# 實作說明

核心功能分布於 config、audio、model、embedding、metadata、index_builder、index_store、search、query、evaluation 模組；ui 與 cli 只負責流程連接。所有路徑由 pathlib 處理，以設定檔目錄解析相對位置。

音訊處理固定為 float32 解碼、聲道算術平均、librosa soxr_hq 重取樣（`fix=False, scale=False`）、按 24 kHz 樣本選段。`fix=False` 保留 soxr 的實際輸出，避免 librosa 預設 ceil 修正因浮點誤差在整秒結尾補一個零樣本。此設定明確納入 feature_config_hash。起點用 `floor(seconds * 24000 + 0.5)`，半開區間；最多 720000 samples。預覽與模型直接使用同一個 selection。

每段約 120000 samples，最後不足設定最短長度才併入上一段；無補零、複製、內部靜音刪除或段間重疊。整個 selection 做去 DC RMS 檢查；各段只使用官方 processor 正規化。卷積最小輸入長度由 config kernels／strides 反推，本次為 400 samples。不同有效長度逐段 batch=1，float32 時間平均、有效秒數加權、最後每層 L2。

MertRuntime 在一個程序只建立一個實例，eval + inference_mode，關閉 TF32，沒有 mixed precision、量化、編譯或額外投影。模型與 processor 來自相同固定本機快照。所有權重載入資訊都必須為空；模型結構與 OOM 屬於全域錯誤。程序共用 RLock 防止不同 session 或建庫同時 forward；模型輸出逐段釋放，僅保留 pooled 向量。

建庫的 build.json 固定候選 ID、metadata 快照、limit、模型與特徵版本。每首 npz 原子替換；續跑驗證來源 hash、shape、float32、有限值、範數、特徵設定與完成狀態。單檔音訊錯誤寫 failures.jsonl；寫入錯誤、模型錯誤及 OOM 不會被當成一般壞檔略過。同一 build 以程序鎖防止同時寫入。

發布前檢查 embeddings、IDs、CSV、失敗清單與 manifest 的完整對應。manifest ready 最後寫入，再同磁碟區原子更新 CURRENT。已發布目錄永不覆寫；對 ready 工作續跑會複製檢查點到新版本。UI 使用固定唯讀 memory-map，重新啟動才載入 CURRENT 的新版本。全量只保存 [N,13,768]，不保存時間 hidden states。

查詢快取 key 由內容 hash、實際樣本範圍與 feature_config_hash 決定。完整 13 層向量可跨同特徵版本索引重用；排名綁定 index_build_id。QuerySession 保存來源、selection、generation、層、query ID、向量與結果；UI 的 gr.State 保存 session token，伺服器 registry 保存該 session 的權威狀態。上傳開始即失效舊 generation，完成分析與顯示時再次檢查 generation，過期工作無法 commit。更換 selection 清空向量；只有層改變時在既有向量上重排並保留 query ID。匯出檢查當前有效結果。

查詢不載入模型即可檢索既有向量。精確 cosine 以 float32 內積排序，同分以 track ID 遞增，沒有曲風、歌手或文字訊息加權。結果播放器惰性產生建庫相同範圍，並檢查原檔 hash。Gradio 使用 File 保留上傳內容，以 WAV 路徑播放實際選段；僅顯示用波形做下採樣，不用來推論。SSR 關閉，不需 Node.js。只允許選段、候選快取與評估匯出路徑作為額外服務路徑。

測試中的 FakeRuntime 只驗證錯誤、續跑與 UI 控制流程。真實整合測試明確使用官方權重及合成雙聲道 MP3，測試資料放於 pytest 暫存目錄，不寫入正式 FMA CURRENT。缺少真實 FMA 與外部歌曲的驗收結果沒有用合成資料代填。

來源：[MERT 模型](https://huggingface.co/m-a-p/MERT-v1-95M)、[固定快照官方程式](https://huggingface.co/m-a-p/MERT-v1-95M/blob/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5/modeling_MERT.py)、[官方 processor](https://huggingface.co/m-a-p/MERT-v1-95M/blob/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5/preprocessor_config.json)、[FMA](https://github.com/mdeff/fma)、[Gradio Audio](https://www.gradio.app/docs/gradio/audio)。
