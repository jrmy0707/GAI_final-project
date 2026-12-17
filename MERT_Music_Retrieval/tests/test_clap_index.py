from pathlib import Path

import pytest
from conftest import make_audio
from conftest_clap import setup_clap

from music_retrieval.clap_index_builder import build_index
from music_retrieval.clap_index_store import load_index
from music_retrieval.common import RetrievalError


def test_clap_resume_and_independent_pointer(config, monkeypatch):
    encoder = setup_clap(config, monkeypatch)
    pointer = config.path("index_root") / "CURRENT"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("original_mert_index", encoding="utf-8")

    def stop(tid, state):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        build_index(config, progress=stop)
    directory = next((config.source.parent / "data/clap_indexes").glob("clap_*"))
    assert encoder.audio_forward_count == 1
    result = build_index(config, resume=directory.name)
    assert result["reused"] == 1 and result["processed"] == 2
    assert encoder.audio_forward_count == 3
    assert pointer.read_text() == "original_mert_index"
    store = load_index(config)
    assert store.embeddings.shape == (3, 512)
    assert store.track_ids.tolist() == [2, 6, 9]
    assert store.tracks.row_index.tolist() == [0, 1, 2]


def test_clap_output_override_cannot_replace_mert_current(config, monkeypatch):
    setup_clap(config, monkeypatch)
    root = config.path("index_root")
    root.mkdir(parents=True)
    pointer = root / "CURRENT"
    pointer.write_text("keep-original", encoding="utf-8")
    with pytest.raises(RetrievalError, match="獨立"):
        build_index(config, output=root)
    assert pointer.read_text(encoding="utf-8") == "keep-original"


def test_clap_rejects_mert_and_mert_rejects_clap(small_index, monkeypatch):
    from music_retrieval.clap_index_store import validate_directory as clap_validate
    from music_retrieval.index_store import validate_directory as mert_validate

    config, mert_result, _ = small_index
    setup_clap(config, monkeypatch)
    clap_result = build_index(config)
    with pytest.raises(RetrievalError):
        clap_validate(Path(mert_result["directory"]))
    with pytest.raises(RetrievalError):
        mert_validate(Path(clap_result["directory"]))


def test_clap_bad_file_corruption_retry_and_feature_guard(config, monkeypatch):
    setup_clap(config, monkeypatch)
    path = config.path("audio_root") / "000/000006.mp3"
    path.write_bytes(b"broken audio")
    result = build_index(config)
    assert result["success"] == 2 and result["failed"] == 1
    make_audio(config, 6)
    retried = build_index(config, resume=result["build_id"], retry_failed=True)
    assert retried["success"] == 3 and retried["reused"] == 2
    config.audio["silence_rms_threshold"] = 1e-5
    with pytest.raises(RetrievalError):
        build_index(config, resume=retried["build_id"])
    target = Path(retried["directory"]) / "embeddings.npy"
    with target.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(RetrievalError, match="checksum"):
        load_index(config)
