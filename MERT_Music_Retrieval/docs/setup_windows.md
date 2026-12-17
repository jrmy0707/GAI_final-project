# Windows 安裝與資料準備

目標為 Windows 64 位元、Python 3.11。這次實測使用 Python 3.11.16、NVIDIA RTX 3060 Ti 8 GB、驅動 610.88、PyTorch 2.6.0+cu124。CPU 模式也在同一 CUDA wheel 上測試通過；原生 CPU wheel 與其他 GPU／驅動尚未測試。

## 新機安裝

安裝 Python 3.11 64 位元後，在專案資料夾執行；不必更改 ExecutionPolicy：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pip==25.1.1 wheel==0.45.1 setuptools==80.9.0
```

本工作區原先只有 Python 3.12，已透過 uv 在 `.runtime` 下載獨立 Python 3.11.16，並建立 `.venv`，所以目前可以直接使用 `.venv/Scripts/python.exe`。若新機也使用 uv，可自行指定工作區內的 Python 安裝及快取位置：

```powershell
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) ".runtime"
$env:UV_CACHE_DIR = Join-Path (Get-Location) ".uv-cache"
uv python install 3.11 --no-bin
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe pip==25.1.1 wheel==0.45.1 setuptools==80.9.0
```

先選擇一種 PyTorch 安裝方式，參照 [PyTorch 官方 Windows 安裝](https://pytorch.org/get-started/locally/) 與 [歷史版本](https://pytorch.org/get-started/previous-versions/) 核對自己的驅動。

本次已驗證的 CUDA 安裝：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

沒有可用 NVIDIA GPU 時，可使用官方 CPU wheel（本次未實測這個 wheel 的安裝）：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

接著安裝鎖定的其餘依賴。`requirements-lock.txt` 刻意不選擇 torch wheel，以保留先前正確安裝的 CPU／CUDA 版本：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
.\.venv\Scripts\python.exe -m pip check
Copy-Item config.example.yaml config.yaml
$env:PYTHONUTF8 = "1"
```

`requirements.txt` 是直接依賴與測試工具的基礎清單，可用於重新解析環境；交付環境的所有套件版本則在 lock 檔。安裝基礎清單也不會選擇 torch wheel。`pyproject.toml` 要求公開 torch 2.6 系列；既有 `2.6.0+cu124` 可滿足此條件。

MERT 的官方自訂模型在 Transformers 4.38.2／torch 2.6.0 上曾出現位置卷積權重漏載，不能把當時的 forward 當作成功。已選用 4.28.1，並強制檢查 `output_loading_info` 四個錯誤清單為空。該版官方自訂程式載入器會要求 nnAudio，因此固定安裝 0.3.3；模型 config 的 `feature_extractor_cqt=false`，程式沒有建立或使用 CQT，沒有安裝 fairseq 或 apex，也沒有修改官方計算。請勿任意升級 Transformers 後混用既有索引。

## 官方 FMA 資料

從 [官方 FMA 專案](https://github.com/mdeff/fma) 取得：

- [fma_small.zip](https://os.unil.cloud.switch.ch/fma/fma_small.zip)
- [fma_metadata.zip](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip)

程式不會自動下載這兩份資料。解壓後應為：

```text
data/raw/fma_small/000/000002.mp3
data/raw/fma_metadata/tracks.csv
```

也可以保留外部磁碟的既有資料，修改設定（YAML 使用 `/` 避免反斜線跳脫）：

```yaml
paths:
  audio_root: "D:/音樂 資料/fma_small"
  tracks_csv: "D:/音樂 資料/fma_metadata/tracks.csv"
```

音檔根目錄直接包含 `000/` 等資料夾，不要多包一層 fma_small。metadata 必須是官方雙層欄名格式；程式先選 Small 再按數值 ID 排序，保留 train／validation／test 全部候選。缺少 Small 歸屬與重複 ID 會停止，缺曲名／歌手則使用顯示備用值。

```powershell
.\.venv\Scripts\python.exe -m music_retrieval doctor --config config.yaml --report logs/doctor.json
.\.venv\Scripts\python.exe -m music_retrieval prepare-model --config config.yaml
.\.venv\Scripts\python.exe -m music_retrieval smoke-test --config config.yaml --report logs/smoke.json
.\.venv\Scripts\python.exe -m music_retrieval prepare-data --config config.yaml --limit 20 --check-audio
.\.venv\Scripts\python.exe -m music_retrieval build-index --config config.yaml --limit 20
.\.venv\Scripts\python.exe -m music_retrieval validate-index --config config.yaml
.\.venv\Scripts\python.exe -m music_retrieval serve --config config.yaml
```

`prepare-model` 首次解析完整 commit SHA，保存到 `paths.model_cache/model-lock.json`，下載權重、設定與官方 Python 程式；之後固定使用相同 SHA。查詢以 ready manifest 中的模型 lock 為準，且僅從本機快照載入。這次 SHA 為 `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`，processor 為官方 Wav2Vec2FeatureExtractor，逐段 `do_normalize=true`。

## 裝置、FFmpeg 與錯誤排除

`device: auto` 使用可用 CUDA，否則 CPU；doctor 與 UI 都顯示實際裝置。明確 `device: cuda` 不可用會報錯。若 CUDA OOM，修改同一設定的 `model.device: cpu`，保留其他數值設定，再以同一 build ID 續跑。已完成歌曲的 device 會保留在各自檢查點，不要求不同裝置 bitwise 相同。

預設 FFmpeg 來自 imageio-ffmpeg 的實際 Windows 執行檔，doctor 會執行 `-version`，不要求手動設定 PATH。必要時可指定：

```yaml
audio:
  ffmpeg_path: "D:/影音工具/ffmpeg/bin/ffmpeg.exe"
```

SoundFile 解碼失敗才啟用 FFmpeg；兩者失敗會說明原因。FFmpeg 以參數列表及 `shell=False` 執行。解碼器版本屬於特徵版本的一部分，改變後需恢復原環境或重建索引。

索引成功但無法試聽時，檢查原 FMA 音檔位置及 SHA256 是否仍與建庫時相同。`validate-index` 不需要模型推論，但會驗證完成索引的 checksum、shape、範數、CSV／ID 對應與候選範圍。索引更新後重啟 UI 才會切換版本。

受限代理執行沙箱可能禁止 loopback socket，使 Windows asyncio 建立 socketpair 時停住。這次 Gradio 測試已在允許本機 socket 的環境通過；直接於一般本機 PowerShell 執行即可，不需修改 Gradio 或改用 WSL。
