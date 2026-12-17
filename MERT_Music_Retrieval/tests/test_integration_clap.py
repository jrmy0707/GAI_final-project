"""Opt-in real FMA + pretrained CLAP test. Requires prepared local snapshots/index."""

import os
from pathlib import Path

import numpy as np
import pytest

from music_retrieval.clap_audio import selected_waveform
from music_retrieval.clap_model import get_encoder
from music_retrieval.clap_query import ClapQueryService, ClapSession
from music_retrieval.common import file_hash, write_json
from music_retrieval.config import load_config
from music_retrieval.playlist_export import export_playlist

pytestmark = [
    pytest.mark.clap,
    pytest.mark.skipif(
        os.getenv("CLAP_RUN_INTEGRATION") != "1",
        reason="set CLAP_RUN_INTEGRATION=1; requires real local FMA and ready CLAP index",
    ),
]


def test_real_fma_projected_self_retrieval_rerank_and_translation(tmp_path):
    project = Path(__file__).resolve().parents[1]
    config = load_config(os.getenv("CLAP_TEST_CONFIG", str(project / "config.yaml")))
    mert_pointer = (config.path("index_root") / "CURRENT").read_bytes()
    mert_manifest = config.path("index_root") / mert_pointer.decode().strip() / "manifest.json"
    mert_hash = file_hash(mert_manifest)
    service = ClapQueryService(config)
    source = service.upload(config.path("audio_root") / "000/000002.mp3")
    session = ClapSession(config)
    session.set_audio(source)
    session.set_original("soft ambient instrumental music without vocals", "en")
    encoder = get_encoder(config, service.lock)
    waveform = selected_waveform(source.audio, session.selection, config.audio)
    vector = encoder.encode_audio_clip(waveform)
    repeated = encoder.encode_audio_clip(waveform)
    assert vector.shape == (512,) and vector.dtype == np.float32
    assert not any(encoder.loading_info.values())
    np.testing.assert_allclose(vector, repeated, atol=2e-5, rtol=2e-5)
    assert float(vector @ service.store.embeddings[service.rows[2]]) >= 0.9999
    snapshot = session.snapshot()
    assert session.commit(snapshot, service.analyze(snapshot), service)
    forwards = encoder.forward_count
    query_id = session.query_id
    for weight in (0.0, 0.5, 1.0):
        for size in (5, 10, 30):
            result = session.rerank(service, weight, size)
            assert result["query_id"] == query_id
            assert len(result["results"]) == min(size, len(service.store.track_ids))
            assert len(set(r["track_id"] for r in result["results"])) == len(result["results"])
    assert encoder.forward_count == forwards
    assert session.result["translation_revision"] is None
    prepared = service.translation.prepare_english("柔和的電子音色，節奏緩慢，適合夜晚放鬆。")
    assert prepared.input_language == "zh" and prepared.english_source == "translation"
    assert prepared.effective_english_text
    english = service.translation.prepare_english("soft piano", "en")
    assert english.translation_revision is None and english.effective_english_text == "soft piano"
    paths = export_playlist(session.result, tmp_path / "真實 歌單.json")
    assert paths[1].read_bytes().startswith(b"\xef\xbb\xbf")
    assert (config.path("index_root") / "CURRENT").read_bytes() == mert_pointer
    assert file_hash(mert_manifest) == mert_hash
    write_json(
        project / "logs" / "integration-clap-fma.json",
        {
            "candidate_count": len(service.store.track_ids),
            "device": encoder.device,
            "self_cosine": float(vector @ service.store.embeddings[service.rows[2]]),
            "repeat_max_diff": float(np.abs(vector - repeated).max()),
            "rerank_extra_forwards": encoder.forward_count - forwards,
            "translation": prepared.to_dict(),
            "mert_index_unchanged": True,
        },
    )
