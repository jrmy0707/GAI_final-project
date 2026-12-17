from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

from music_retrieval.common import write_json
from music_retrieval.config import DEFAULTS, load_config


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "中文 專案" / "config.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(deepcopy(DEFAULTS)), encoding="utf-8")
    cfg = load_config(path)
    write_json(
        cfg.lock_path,
        {
            "model_id": "m-a-p/MERT-v1-95M",
            "revision": "a" * 40,
            "processor": {"sampling_rate": 24000, "do_normalize": True},
        },
    )
    return cfg


def make_metadata(config, ids=(9, 2, 6), subsets=None):
    columns = pd.MultiIndex.from_tuples(
        [("set", "subset"), ("track", "title"), ("artist", "name"), ("track", "genre_top")]
    )
    rows = [[(subsets or {}).get(i, "small"), f"歌曲 {i}", "歌手", "Rock"] for i in ids]
    frame = pd.DataFrame(rows, index=ids, columns=columns)
    frame.index.name = "track_id"
    path = config.path("tracks_csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)
    return frame


def make_audio(config, tid, seconds=0.5):
    from music_retrieval.metadata import audio_relpath

    path = config.path("audio_root") / audio_relpath(tid)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * 24000)) / 24000
    # WAV container under an mp3 filename is a unit-test fixture only; real MP3
    # codecs are tested separately with FFmpeg and real MERT integration.
    sf.write(path, 0.1 * np.sin(2 * np.pi * (220 + tid) * t), 24000, format="WAV", subtype="PCM_16")
    return path


class FakeRuntime:
    """Test double for control-flow tests; never claimed as real MERT."""

    device = "cpu"
    forward_count = 0

    def segment_means(self, waveform):
        self.forward_count += 1
        values = np.arange(13 * 768, dtype=np.float32).reshape(13, 768) / 10000 + 0.01
        values[:, 0] = float(np.abs(waveform).mean())
        return values


@pytest.fixture
def fake_runtime(monkeypatch):
    from music_retrieval import index_builder, model

    runtime = FakeRuntime()
    monkeypatch.setattr(index_builder, "get_runtime", lambda *a: runtime)
    monkeypatch.setattr(model, "get_runtime", lambda *a: runtime)
    return runtime


@pytest.fixture
def small_index(config, fake_runtime):
    from music_retrieval.index_builder import build_index

    make_metadata(config)
    for tid in (2, 6, 9):
        make_audio(config, tid)
    result = build_index(config)
    return config, result, fake_runtime
