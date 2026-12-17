from types import SimpleNamespace

import pytest
import torch
from conftest_clap import setup_clap

from music_retrieval.clap_model import ClapEncoder, text_tokens
from music_retrieval.common import RetrievalError
from music_retrieval.extension_cli import clear_extension_cache
from music_retrieval.model_manager import ModelManager
from music_retrieval.model_snapshots import audio_identity


def test_clap_token_limit_includes_special_tokens(config, monkeypatch):
    from music_retrieval import clap_model

    class Tokenizer:
        model_max_length = 512

        def __call__(self, *a, **kw):
            assert kw["truncation"] is False
            return {"input_ids": torch.ones((1, 257), dtype=torch.long)}

    monkeypatch.setattr(
        clap_model, "clap_processor", lambda *a: SimpleNamespace(tokenizer=Tokenizer())
    )
    with pytest.raises(RetrievalError, match="257.*256"):
        text_tokens(config, {"text_max_positions": 514, "text_pad_token_id": 1}, "long text")


def test_projected_contract_rejects_hidden_state_objects():
    with pytest.raises(RetrievalError):
        ClapEncoder.projected(SimpleNamespace(last_hidden_state=torch.ones(1, 100, 512)), "audio")
    with pytest.raises(RetrievalError):
        ClapEncoder.projected(torch.ones(1, 768), "audio")


def test_model_manager_moves_only_one_audio_model_and_can_release():
    manager = ModelManager()

    class Model:
        def __init__(self):
            self.location = "cpu"

        def to(self, value):
            self.location = value
            return self

    a = SimpleNamespace(model=Model(), device="cpu", requested_device="cuda")
    b = SimpleNamespace(model=Model(), device="cpu", requested_device="cuda")
    manager.register("mert", a)
    manager.register("clap", b)
    with manager.use(a):
        assert a.device == "cuda" and b.device == "cpu"
    with manager.use(b):
        assert a.device == "cpu" and b.device == "cuda"
    manager.unload("clap")
    assert b.model is None


def test_audio_identity_excludes_playlist_and_translation(config, monkeypatch):
    from music_retrieval.model_snapshots import read_lock

    setup_clap(config, monkeypatch)
    lock = read_lock(config, "clap")
    first = audio_identity(config, lock)[1]
    config.data["playlist"]["default_text_weight"] = 0.9
    config.data["playlist"]["default_size"] = 20
    config.data["translation"]["max_new_tokens"] = 80
    config.data["clap"]["device"] = "cpu"
    assert audio_identity(config, lock)[1] == first


def test_extension_cache_clear_preserves_all_indexes(config, monkeypatch):
    from music_retrieval.extension_config import extension_path

    setup_clap(config, monkeypatch)
    audio = extension_path(config, "clap", "audio_cache") / "features"
    audio.mkdir(parents=True)
    (audio / "test.npz").write_bytes(b"test")
    protected = config.path("model_cache") / "keep.bin"
    protected.write_bytes(b"weights")
    report = clear_extension_cache(config, "clap")
    assert report["cleared_files"] == 1 and protected.exists()


@pytest.mark.parametrize(
    "section,key,target",
    [
        ("clap", "index_root", "data/indexes"),
        ("clap", "audio_cache", "data/query_cache/features"),
        ("translation", "cache_dir", "data/model_cache"),
        ("clap", "text_cache", "data/query_cache/clap_audio"),
    ],
)
def test_extension_path_collisions_fail_before_writing(config, section, key, target):
    from music_retrieval.extension_config import validate_extension_paths

    config.data["clap"]["enabled"] = True
    config.data[section][key] = target
    with pytest.raises(RetrievalError):
        validate_extension_paths(config)


def test_old_config_does_not_require_unused_extension_paths(config):
    from music_retrieval.extension_config import validate_extension_paths

    config.data["paths"]["index_root"] = "data"
    validate_extension_paths(config)


def test_complete_model_prepare_can_repeat_offline(config, monkeypatch, tmp_path):
    import huggingface_hub

    from music_retrieval import model_snapshots
    from music_retrieval.common import write_json

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("config.json", "pytorch_model.bin", "preprocessor_config.json"):
        (snapshot / name).write_text("ready", encoding="utf-8")
    lock = {
        "backend": "clap",
        "model_id": "laion/larger_clap_music",
        "revision": "c" * 40,
        "weight_file": "pytorch_model.bin",
        "tokenizer": {"files": {}},
    }
    write_json(model_snapshots.lock_path(config, "clap"), lock)
    monkeypatch.setattr(model_snapshots, "snapshot_path", lambda *a: str(snapshot))

    def forbidden(*a, **kw):
        raise AssertionError("complete pinned model must not contact Hugging Face")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", forbidden)
    assert model_snapshots.prepare_snapshot(config, "clap") == lock
