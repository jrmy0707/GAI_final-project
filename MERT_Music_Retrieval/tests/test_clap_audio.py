import numpy as np
import pytest
import soundfile as sf

from music_retrieval.clap_audio import load_audio, select_samples, split_windows
from music_retrieval.clap_model import aggregate_windows
from music_retrieval.common import RetrievalError


@pytest.mark.parametrize(
    "size,expected",
    [
        (1440000, [480000] * 3),
        (960001, [480000, 480000, 1]),
        (492000, [480000, 12000]),
        (12000, [12000]),
    ],
)
def test_fixed_windows_never_merge_or_drop_tail(size, expected):
    source = np.arange(size, dtype=np.float32)
    windows = split_windows(source)
    assert [len(w) for w in windows] == expected
    np.testing.assert_array_equal(np.concatenate(windows), source)
    assert max(map(len, windows)) <= 480000


def test_clap_window_normalization_before_weighting():
    a = np.zeros(512, np.float32)
    b = np.zeros_like(a)
    a[0], b[1] = 2, 9
    pooled = aggregate_windows([a, b], [480000, 240000])
    np.testing.assert_allclose(pooled[:2], np.array([2, 1]) / np.sqrt(5), atol=1e-7)
    with pytest.raises(RetrievalError):
        aggregate_windows([a, np.zeros_like(a)], [480000, 1])


def test_start_sample_rounding_and_bounds():
    assert select_samples(2000000, 0.5 / 48000).start == 1
    assert select_samples(1440001, 1 / 48000).end == 1440001
    assert select_samples(12000).end == 12000
    with pytest.raises(RetrievalError):
        select_samples(12000, 0.1)
    with pytest.raises(RetrievalError):
        select_samples(1440001, 2 / 48000)


def test_clap_uses_original_bandwidth_in_chinese_path(config, tmp_path):
    from music_retrieval.audio import load_audio as load_mert

    path = tmp_path / "中文 高頻音訊.wav"
    t = np.arange(22050) / 44100
    wave = (0.1 * np.sin(2 * np.pi * 18000 * t)).astype(np.float32)
    sf.write(path, np.stack([wave, wave], axis=1), 44100, subtype="FLOAT")
    clap = load_audio(path, config.audio)
    mert = load_mert(path, config.audio)
    assert len(clap.waveform) == 24000 and clap.source_sample_rate == 44100
    assert float(np.sqrt(np.mean(clap.waveform**2))) > 0.05
    assert float(np.sqrt(np.mean(mert.waveform**2))) < 0.005
