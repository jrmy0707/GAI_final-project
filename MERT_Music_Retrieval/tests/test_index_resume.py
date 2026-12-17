from pathlib import Path

import pytest
from conftest import make_audio, make_metadata

from music_retrieval.common import ModelError, RetrievalError
from music_retrieval.index_builder import build_index
from music_retrieval.index_store import load_index, validate_directory
from music_retrieval.metadata import prepare_data, read_small


def test_metadata_uses_ids_small_filter_and_fallbacks(config):
    frame = make_metadata(config, ids=(9, 2, 6, 12), subsets={12: "large"})
    frame.loc[2, ("track", "title")] = None
    frame.loc[2, ("artist", "name")] = None
    frame.to_csv(config.path("tracks_csv"))
    small = read_small(config.path("tracks_csv"), 2)
    assert small.track_id.tolist() == [2, 6]
    assert small.iloc[0].title == "Track 2"
    assert small.iloc[0].artist == "未知歌手"
    assert small.iloc[0].audio_relpath == "000/000002.mp3"
    make_audio(config, 2)
    report = prepare_data(config, 2, check_audio=True)
    assert report["small_expected"] == 3
    assert report["scope_candidates"] == 2
    assert report["found_files"] == report["missing_files"] == report["success"] == 1


@pytest.mark.parametrize("bad", ["duplicate", "missing_subset", "bad_id"])
def test_metadata_rejects_ambiguous_mapping(config, bad):
    frame = make_metadata(config)
    if bad == "duplicate":
        frame.index = [2, 2, 6]
    if bad == "missing_subset":
        frame = frame.drop(columns=[("set", "subset")])
    if bad == "bad_id":
        frame.index = [1.5, 2, 6]
    frame.to_csv(config.path("tracks_csv"))
    with pytest.raises(RetrievalError):
        read_small(config.path("tracks_csv"))


def test_interrupt_resume_does_not_recompute_completed(config, fake_runtime):
    make_metadata(config)
    for tid in (2, 6, 9):
        make_audio(config, tid)

    def interrupt(tid, state):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        build_index(config, progress=interrupt)
    directory = next(config.path("index_root").glob("index_*"))
    assert not (config.path("index_root") / "CURRENT").exists()
    assert fake_runtime.forward_count == 1
    result = build_index(config, resume=directory.name)
    assert result["success"] == 3 and result["reused"] == 1
    assert fake_runtime.forward_count == 3
    store = load_index(config)
    assert store.track_ids.tolist() == [2, 6, 9]
    assert store.tracks.row_index.tolist() == [0, 1, 2]


def test_corrupt_checkpoint_and_changed_source_are_recomputed(small_index):
    config, original, runtime = small_index
    directory = Path(original["directory"])
    (directory / "checkpoints" / "000002.npz").write_bytes(b"truncated")
    make_audio(config, 6, seconds=0.6)
    result = build_index(config, resume=original["build_id"])
    assert result["reused"] == 1 and result["processed"] == 2
    assert runtime.forward_count == 5
    assert result["build_id"] != original["build_id"]
    assert validate_directory(directory).manifest["status"] == "ready"


def test_failures_retry_and_scope(config, fake_runtime):
    make_metadata(config)
    make_audio(config, 2)
    path = make_audio(config, 6)
    path.write_bytes(b"broken")
    original = build_index(config, limit=3)
    store = load_index(config)
    assert original["success"] == 1 and original["failed"] == 2
    assert store.manifest["candidate_count"] == 3
    assert store.track_ids.tolist() == [2]
    make_audio(config, 6)
    make_audio(config, 9)
    retried = build_index(config, resume=original["build_id"], retry_failed=True)
    assert retried["success"] == 3 and retried["failed"] == 0
    assert retried["reused"] == 1
    with pytest.raises(RetrievalError, match="limit"):
        build_index(config, resume=retried["build_id"], limit=20)


def test_config_mismatch_and_corrupt_final_vectors(small_index):
    config, result, runtime = small_index
    config.audio["silence_rms_threshold"] = 1e-5
    with pytest.raises(RetrievalError, match="不相容"):
        build_index(config, resume=result["build_id"])
    path = Path(result["directory"]) / "embeddings.npy"
    with path.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(RetrievalError, match="checksum"):
        load_index(config)


def test_global_model_error_stops_without_current(config, fake_runtime, monkeypatch):
    make_metadata(config)
    for tid in (2, 6, 9):
        make_audio(config, tid)

    def fail(waveform):
        raise ModelError("CUDA OOM: test injected global failure")

    monkeypatch.setattr(fake_runtime, "segment_means", fail)
    with pytest.raises(ModelError):
        build_index(config)
    assert not (config.path("index_root") / "CURRENT").exists()
