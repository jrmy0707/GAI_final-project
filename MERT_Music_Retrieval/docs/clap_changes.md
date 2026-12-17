# CLAP 整合變更紀錄

日期：2026-12-07。根目錄兩份規格書與 `archive/` 原始音樂未修改；修改前程式、設定與文件備份為 `logs/extension_before_20261207_164852.zip`，原 MERT ready 索引與 manifest 保留。

新增 CLAP 音訊前處理、projected audio/text encoder、獨立建庫／loader、翻譯服務、純 NumPy 校準與融合、分層快取與查詢 session、JSON／CSV 匯出。CLI 新增 backend 選擇及 `playlist`。新增設定區段及 SentencePiece／Sacremoses，原數值相依套件維持版本。

原 Gradio UI 移至 `ui_mert.py` 的 tab builder，`ui.py` 組成單一 Blocks／兩個 Tabs／一次 launch；`ui_clap.py` 管理獨立上傳、狀態、延遲工作與過期事件。MERT `UiController` 相容匯出保留。兩個音訊模型的搬移與推論透過共同 `model_manager.py` 鎖定，一次只有一個 CUDA 常駐模型。MERT 原特徵定義、pooling、快取 identity 及排名均維持；實際 13 層向量與前 5 名回歸紀錄見驗收文件。

以官方固定修訂下載 CLAP 與 Marian，保留真實 loading info、processor／tokenizer 摘要。加入可選 HTTP Range 續傳與 SHA256 校驗，完整本機快照可重複離線準備。擴充路徑增加碰撞檢查，快取清除各自限於生成檔案。

新增數學、切窗、來源取樣率、翻譯長度、非同步失效、選擇性快取、雙 UI、續跑、索引交叉拒絕與下載完整性測試，以及使用真實本機 FMA 的 opt-in CLAP 整合測試。原 MERT 測試保留。
