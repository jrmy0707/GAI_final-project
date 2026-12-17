from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import AudioError, decode
from .common import atomic_write

SAMPLE_RATE = 48000


@dataclass
class ClapAudio:
    waveform: np.ndarray
    source_sample_rate: int
    source_frames: int
    backend: str

    @property
    def source_duration(self):
        return self.source_frames / self.source_sample_rate


@dataclass(frozen=True)
class ClapSelection:
    start: int
    end: int

    @property
    def duration(self):
        return (self.end - self.start) / SAMPLE_RATE


def load_audio(path, settings):
    raw, sr, backend = decode(Path(path), settings.get("ffmpeg_path"))
    waveform = raw.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        import librosa

        waveform = librosa.resample(
            waveform,
            orig_sr=sr,
            target_sr=SAMPLE_RATE,
            res_type=settings["resample_type"],
            fix=False,
            scale=False,
        )
    return ClapAudio(np.ascontiguousarray(waveform, dtype=np.float32), sr, len(raw), backend)


def select_samples(total_samples, start_sec=0.0):
    if (
        isinstance(start_sec, bool)
        or not isinstance(start_sec, (float, int))
        or not math.isfinite(start_sec)
        or start_sec < 0
    ):
        raise AudioError("CLAP 起點必須為有限非負秒數")
    start = math.floor(start_sec * SAMPLE_RATE + 0.5)
    if total_samples < 1440000:
        if start != 0:
            raise AudioError("不足 30 秒時使用完整音訊，起點須為 0")
        return ClapSelection(0, total_samples)
    if start > total_samples - 1440000:
        raise AudioError(f"起點超出範圍；最大 {(total_samples - 1440000) / SAMPLE_RATE:.6f} 秒")
    return ClapSelection(start, start + 1440000)


def validate_waveform(waveform, settings):
    if waveform.ndim != 1 or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
        raise AudioError("CLAP 輸入須為有限值 float32 單聲道波形")
    if len(waveform) < math.ceil(settings["min_segment_seconds"] * SAMPLE_RATE):
        raise AudioError(f"音訊不足 {settings['min_segment_seconds']} 秒，請選擇較長音訊")
    centered = waveform.astype(np.float64) - float(waveform.mean(dtype=np.float64))
    if float(np.sqrt(np.mean(centered * centered))) < settings["silence_rms_threshold"]:
        raise AudioError("選段近乎無聲（去除直流後 RMS 過低），請重新選段")


def selected_waveform(audio, selection, settings):
    if not 0 <= selection.start < selection.end <= len(audio.waveform):
        raise AudioError("CLAP 選段為空或超出範圍")
    waveform = audio.waveform[selection.start : selection.end]
    validate_waveform(waveform, settings)
    return waveform


def split_windows(waveform):
    if not len(waveform):
        raise AudioError("CLAP 音訊為空")
    return [waveform[i : i + 480000] for i in range(0, len(waveform), 480000)]


def write_preview(path, waveform):
    path = Path(path)
    atomic_write(path, lambda f: sf.write(f, waveform, SAMPLE_RATE, format="WAV", subtype="FLOAT"))
    return path
