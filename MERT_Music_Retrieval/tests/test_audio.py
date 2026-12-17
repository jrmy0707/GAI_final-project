import subprocess

import numpy as np
import pytest
import soundfile as sf

from music_retrieval import audio
from music_retrieval.audio import (
    AudioError,
    load_audio,
    select_samples,
    selected_waveform,
    split_segments,
)


@pytest.mark.parametrize(
    "length,expected",
    [
        (720000, [120000] * 6),
        (6000, [6000]),
        (120001, [120001]),
        (126000, [120000, 6000]),
        (246000, [120000, 120000, 6000]),
        (245999, [120000, 125999]),
    ],
)
def test_segments_use_every_sample_once(config, length, expected):
    waveform = np.arange(length, dtype=np.float32)
    parts = split_segments(waveform, config.audio)
    assert [len(x) for x in parts] == expected
    np.testing.assert_array_equal(np.concatenate(parts), waveform)


def test_sample_rounding_and_short_clip():
    assert select_samples(1000000, 0.5 / 24000).start == 1
    assert select_samples(10000, 0).end == 10000
    assert select_samples(720001, 1 / 24000).end == 720001
    with pytest.raises(AudioError):
        select_samples(720001, 2 / 24000)
    with pytest.raises(AudioError):
        select_samples(10000, 1)
    with pytest.raises(AudioError):
        select_samples(10000, float("nan"))


def test_stereo_pcm_resample_chinese_path(config, tmp_path):
    path = tmp_path / "我的 音樂.wav"
    t = np.arange(44100) / 44100
    left = (12000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)
    sf.write(path, np.stack([left, np.zeros_like(left)], axis=1), 44100, subtype="PCM_16")
    result = load_audio(path, config.audio)
    assert result.waveform.dtype == np.float32
    assert len(result.waveform) == 24000
    assert 0.12 < result.waveform.max() < 0.2
    assert result.source_duration == 1


@pytest.mark.parametrize(
    "extension,codec", [("wav", "pcm_s16le"), ("mp3", "libmp3lame"), ("flac", "flac")]
)
def test_real_codecs_and_preview(config, tmp_path, extension, codec):
    path = tmp_path / f"中文 空白.{extension}"
    subprocess.run(
        [
            audio.ffmpeg_executable(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.4:sample_rate=44100",
            "-acodec",
            codec,
            str(path),
        ],
        check=True,
        capture_output=True,
        shell=False,
    )
    result = load_audio(path, config.audio)
    waveform = selected_waveform(result, select_samples(len(result.waveform)), config.audio)
    preview = audio.write_preview(tmp_path / "預覽.wav", waveform)
    restored, sr = sf.read(preview, dtype="float32")
    assert sr == 24000
    np.testing.assert_array_equal(restored, waveform)


def test_ffmpeg_fallback(config, tmp_path, monkeypatch):
    path = tmp_path / "備援.wav"
    sf.write(path, np.sin(np.arange(24000) * 0.04).astype(np.float32), 24000)
    original = sf.read

    def fail_path_only(file, *args, **kwargs):
        if isinstance(file, str):
            raise RuntimeError("forced primary decoder failure")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(sf, "read", fail_path_only)
    result = load_audio(path, config.audio)
    assert result.backend.startswith("ffmpeg version")
    assert len(result.waveform) == 24000


@pytest.mark.parametrize("kind", ["empty", "nan", "dc", "silent", "short", "corrupt"])
def test_invalid_audio(config, tmp_path, kind):
    path = tmp_path / "invalid.wav"
    data = np.zeros(24000, dtype=np.float32)
    if kind == "empty":
        data = data[:0]
    if kind == "nan":
        data[4] = np.nan
    if kind == "dc":
        data += 0.5
    if kind == "short":
        data = np.sin(np.arange(1000)).astype(np.float32)
    if kind == "corrupt":
        path.write_bytes(b"not audio")
    else:
        sf.write(path, data, 24000, subtype="FLOAT")
    with pytest.raises(AudioError):
        decoded = load_audio(path, config.audio)
        selected_waveform(decoded, select_samples(len(decoded.waveform)), config.audio)
