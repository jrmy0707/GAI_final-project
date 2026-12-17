# GAI_final-project
something with music embedding

本機 Windows 音樂檢索專案，包含 MERT 相似歌曲搜尋與 CLAP 歌曲＋文字歌單介面。

- [`MERT_Music_Retrieval/`](MERT_Music_Retrieval/)：Python 程式、Gradio 介面、測試與驗證紀錄。
- [`archive/`](archive/)：FMA Small 原始音樂與 metadata，透過 Git LFS 儲存（約 8.8 GiB）。各歌曲授權資訊保留於原始資料集中。

下載完整資料集前，請先安裝 [Git LFS](https://git-lfs.com/)，再執行：

```powershell
git lfs install
git clone https://github.com/jrmy0707/GAI_final-project.git
Set-Location GAI_final-project
git lfs pull
```

虛擬環境、預訓練模型快取、產生的 embedding／索引及本機 `config.yaml` 依專案 `.gitignore` 排除。新電腦需依 [Windows 安裝指南](MERT_Music_Retrieval/docs/setup_windows.md) 建立環境、下載模型並重建索引；CLAP 設定見 [擴充安裝指南](MERT_Music_Retrieval/docs/clap_setup_windows.md)。

若使用本 repo 的資料集，請在專案的設定檔指定以下相對路徑（相對於設定檔所在目錄）：

```yaml
paths:
  audio_root: ../archive/fma_small/fma_small
  tracks_csv: ../archive/fma_metadata/fma_metadata/tracks.csv
```

操作與建庫命令請見 [專案 README](MERT_Music_Retrieval/README.md)。
