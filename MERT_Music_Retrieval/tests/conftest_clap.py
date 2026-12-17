"""Explicit test doubles for control flow; real model reports are separate."""

import numpy as np

from music_retrieval.clap_model import unit_vector
from music_retrieval.common import write_json


class FakeClap:
    device = "cpu"

    def __init__(self):
        self.forward_count = self.audio_forward_count = self.text_forward_count = 0

    def encode_audio_clip(self, waveform):
        self.forward_count += 1
        self.audio_forward_count += 1
        v = np.zeros(512, np.float32)
        v[0], v[2] = 1, float(np.std(waveform))
        return unit_vector(v)

    def encode_english_text(self, text):
        self.forward_count += 1
        self.text_forward_count += 1
        v = np.zeros(512, np.float32)
        v[0], v[1] = 0.1, 1 + len(text) / 100
        return unit_vector(v)


def fake_tokens(config, lock, text):
    from music_retrieval.common import RetrievalError

    count = len(text.split()) + 2
    maximum = config.data["playlist"]["max_text_tokens"]
    if count > maximum:
        raise RetrievalError(f"{count} tokens，上限 {maximum}")
    return None, count, maximum


def setup_clap(config, monkeypatch):
    from conftest import make_audio, make_metadata

    from music_retrieval import clap_index_builder, clap_query, ui_clap

    config.data["clap"]["enabled"] = True
    lock = {
        "backend": "clap",
        "model_id": "laion/larger_clap_music",
        "revision": "c" * 40,
        "processor": {"sampling_rate": 48000},
        "projection_dim": 512,
        "tokenizer": {"model_max_length": 512},
        "text_max_positions": 514,
        "text_pad_token_id": 1,
    }
    write_json(config.path("model_cache") / "clap" / "model-lock.json", lock)
    encoder = FakeClap()
    monkeypatch.setattr(clap_index_builder, "get_encoder", lambda *a: encoder)
    monkeypatch.setattr(clap_query, "get_encoder", lambda *a: encoder)
    monkeypatch.setattr(clap_query, "text_tokens", fake_tokens)
    monkeypatch.setattr(ui_clap, "text_tokens", fake_tokens)
    make_metadata(config)
    for tid in (2, 6, 9):
        make_audio(config, tid)
    return encoder
