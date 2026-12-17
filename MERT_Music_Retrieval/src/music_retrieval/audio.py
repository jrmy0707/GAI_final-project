from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import RetrievalError, atomic_write

SAMPLE_RATE = 24000


class AudioError(RetrievalError):
    pass


@dataclass
class AudioData:
    waveform: np.ndarray
    source_sample_rate: int
    source_frames: int
    backend: str

    @property
    def source_duration(self):
        return self.source_frames / self.source_sample_rate

    @property
    def duration(self):
        return len(self.waveform) / SAMPLE_RATE


@dataclass(frozen=True)
class Selection:
    start: int
    end: int

    @property
    def duration(self):
        return (self.end - self.start) / SAMPLE_RATE


@lru_cache(maxsize=8)
def ffmpeg_executable(configured: str | None = None) -> str:
    if configured:
        p = Path(configured)
        if not p.is_file():
            raise AudioError(f"指定的 FFmpeg 不存在：{p}")
        return str(p.resolve())
    import imageio_ffmpeg

    try:
        p = imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError:
        p = shutil.which("ffmpeg")
    if not p:
        raise AudioError("找不到 FFmpeg，請安裝 imageio-ffmpeg 或設定 audio.ffmpeg_path")
    return str(p)


@lru_cache(maxsize=8)
def decoder_identity(configured: str | None = None):
    exe = ffmpeg_executable(configured)
    try:
        version = (
            subprocess.run(
                [exe, "-version"], shell=False, capture_output=True, timeout=15, check=True
            )
            .stdout.decode("utf-8", "replace")
            .splitlines()[0]
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise AudioError(f"FFmpeg 無法執行：{exe}：{e}") from e
    return {
        "strategy": "soundfile_then_ffmpeg_pcm_f32_wav_v1",
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "ffmpeg": version,
    }


def decode(path: Path, ffmpeg_path=None) -> tuple[np.ndarray, int, str]:
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"音檔不存在：{path}")
    if path.suffix.lower() not in {".wav", ".mp3", ".flac"}:
        raise AudioError("請使用 WAV、MP3 或 FLAC 原始音檔")
    try:
        waveform, sr = sf.read(str(path), dtype="float32", always_2d=True)
        backend = "soundfile/" + sf.__libsndfile_version__
    except (RuntimeError, ValueError, sf.LibsndfileError) as first:
        # WAV preserves native sample rate and channel count. Unknown stream lengths
        # from a pipe are handled by libsndfile; raw PCM would lose this metadata.
        import io

        try:
            r = subprocess.run(
                [
                    ffmpeg_executable(ffmpeg_path),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-f",
                    "wav",
                    "-acodec",
                    "pcm_f32le",
                    "pipe:1",
                ],
                capture_output=True,
                shell=False,
                timeout=300,
            )
            if r.returncode:
                raise AudioError(r.stderr.decode("utf-8", "replace")[-2000:])
            waveform, sr = sf.read(io.BytesIO(r.stdout), dtype="float32", always_2d=True)
            backend = decoder_identity(ffmpeg_path)["ffmpeg"]
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
            raise AudioError(f"無法解碼 {path.name}：SoundFile={first}；FFmpeg={e}") from e
    if type(sr) is not int or sr <= 0 or sr > 768000:
        raise AudioError(f"非法取樣率：{sr}")
    if waveform.size == 0 or waveform.shape[0] == 0:
        raise AudioError("音檔為空")
    if not np.isfinite(waveform).all():
        raise AudioError("音訊含 NaN／Inf，請更換音檔")
    return waveform, sr, backend


def load_audio(path: Path, settings: dict) -> AudioData:
    waveform, sr, backend = decode(path, settings.get("ffmpeg_path"))
    frames = len(waveform)
    mono = waveform.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        import librosa

        # Keep soxr's actual output count. librosa's default ceil/fix step can
        # append a zero sample to an exact 1s 44.1k→24k resample due to roundoff.
        mono = librosa.resample(
            mono,
            orig_sr=sr,
            target_sr=SAMPLE_RATE,
            res_type=settings["resample_type"],
            fix=False,
            scale=False,
        )
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    if not len(mono) or not np.isfinite(mono).all():
        raise AudioError("重取樣後音訊無效")
    return AudioData(mono, sr, frames, backend)


def select_samples(total_samples: int, start_sec: float = 0.0) -> Selection:
    if not isinstance(start_sec, (float, int)) or not math.isfinite(start_sec):
        raise AudioError("選段起點必須為有限秒數")
    if start_sec < 0:
        raise AudioError("起點不可小於 0")
    maximum = max(0, total_samples - 720000)
    start = math.floor(start_sec * SAMPLE_RATE + 0.5)
    if total_samples < 720000:
        if start != 0:
            raise AudioError("不足 30 秒的音檔須使用完整音訊，起點為 0")
        return Selection(0, total_samples)
    if start > maximum:
        raise AudioError(f"起點超出範圍，最大 {maximum / SAMPLE_RATE:.6f} 秒")
    return Selection(start, start + 720000)


def selected_waveform(audio: AudioData, selection: Selection, settings: dict) -> np.ndarray:
    if not 0 <= selection.start < selection.end <= len(audio.waveform):
        raise AudioError("選段為空或超出範圍")
    waveform = audio.waveform[selection.start : selection.end]
    validate_waveform(waveform, settings)
    return waveform


def validate_waveform(waveform: np.ndarray, settings: dict):
    if waveform.ndim != 1 or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
        raise AudioError("模型輸入必須為有限值 float32 單聲道波形")
    if len(waveform) < math.ceil(settings["min_segment_seconds"] * SAMPLE_RATE):
        raise AudioError(f"選段不足 {settings['min_segment_seconds']} 秒，請選擇較長音訊")
    centered = waveform.astype(np.float64) - float(np.mean(waveform, dtype=np.float64))
    rms = float(np.sqrt(np.mean(centered * centered)))
    if rms < settings["silence_rms_threshold"]:
        raise AudioError("選段近乎無聲（去除直流後 RMS 過低），請重新選段")


def split_segments(waveform: np.ndarray, settings: dict) -> list[np.ndarray]:
    size = int(settings["chunk_seconds"] * SAMPLE_RATE)
    minimum = math.ceil(settings["min_segment_seconds"] * SAMPLE_RATE)
    if len(waveform) < minimum:
        raise AudioError("選段過短")
    segments = [waveform[i : i + size] for i in range(0, len(waveform), size)]
    if len(segments) > 1 and len(segments[-1]) < minimum:
        boundary = (len(segments) - 2) * size
        segments[-2:] = [waveform[boundary:]]
    return segments


def write_preview(path: Path, waveform: np.ndarray) -> Path:
    # Pass a file path to Gradio so it cannot normalize a numpy waveform.
    atomic_write(path, lambda f: sf.write(f, waveform, SAMPLE_RATE, format="WAV", subtype="FLOAT"))
    return path
