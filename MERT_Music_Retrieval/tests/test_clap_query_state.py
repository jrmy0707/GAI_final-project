import threading
from dataclasses import replace

import pytest
from conftest_clap import setup_clap

from music_retrieval.clap_index_builder import build_index
from music_retrieval.clap_query import ClapQueryService
from music_retrieval.common import RetrievalError
from music_retrieval.playlist_export import export_playlist
from music_retrieval.translation import EnglishPreparation
from music_retrieval.ui_clap import ClapUiController


def ready(config, monkeypatch):
    encoder = setup_clap(config, monkeypatch)
    build_index(config)
    service = ClapQueryService(config)
    controller = ClapUiController(service)
    session = controller.session("one")
    session.set_audio(service.upload(config.path("audio_root") / "000/000002.mp3"))
    session.set_original("soft music without vocals", "en")
    return service, controller, session, encoder


def run(controller):
    return controller.work("one", controller.begin("one"))


def test_weight_size_and_selective_text_audio_cache(config, monkeypatch):
    service, c, s, encoder = ready(config, monkeypatch)
    assert run(c)["accepted"]
    query_id = s.query_id
    counts = (encoder.audio_forward_count, encoder.text_forward_count)
    s.rerank(service, 0.0, 5)
    s.rerank(service, 1.0, 30)
    assert s.query_id == query_id and len(s.result["results"]) == 3
    assert counts == (encoder.audio_forward_count, encoder.text_forward_count)
    audio = s.audio_vector
    s.set_english("bright acoustic guitars")
    with pytest.raises(RetrievalError):
        s.exportable(service.store.manifest["build_id"])
    assert s.audio_vector is audio
    run(c)
    assert encoder.audio_forward_count == counts[0] and encoder.text_forward_count == counts[1] + 1
    text = s.text_vector
    new = service.upload(config.path("audio_root") / "000/000006.mp3")
    s.set_audio(new)
    assert s.text_vector is text
    run(c)
    assert encoder.text_forward_count == counts[1] + 1
    assert encoder.audio_forward_count == counts[0] + 1


def test_new_original_invalidates_manual_english_and_old_options(config, monkeypatch):
    service, c, s, encoder = ready(config, monkeypatch)
    run(c)
    s.set_english("manual description")
    s.set_original("different original", "auto")
    assert s.prepared is None and s.text_vector is None and s.audio_vector is not None
    before = encoder.forward_count
    with pytest.raises(RetrievalError):
        s.rerank(service, 0.8, 10)
    assert encoder.forward_count == before
    with pytest.raises(RetrievalError):
        s.exportable(service.store.manifest["build_id"])


def test_slow_translation_cannot_overwrite_manual_english(config, monkeypatch):
    service, c, s, encoder = ready(config, monkeypatch)
    s.set_original("柔和鋼琴", "zh")
    entered, release = threading.Event(), threading.Event()

    def delayed(text, language):
        entered.set()
        assert release.wait(10)
        return EnglishPreparation(
            text, language, "zh", "soft piano", "soft piano", "translation", "e" * 40, "hash"
        )

    monkeypatch.setattr(service.translation, "prepare_english", delayed)
    job = c.begin("one", "english")
    outputs = []
    worker = threading.Thread(target=lambda: outputs.append(c.work("one", job)))
    worker.start()
    assert entered.wait(10)
    s.set_english("my own English version")
    release.set()
    worker.join(10)
    assert outputs[0]["accepted"] is False
    assert s.prepared.effective_english_text == "my own English version"


def test_new_upload_discards_running_generation_and_latest_options_win(config, monkeypatch):
    service, c, s, encoder = ready(config, monkeypatch)
    job = c.begin("one")
    s.set_audio(service.upload(config.path("audio_root") / "000/000006.mp3"))
    assert c.work("one", job)["accepted"] is False
    assert s.result is None
    original = service.analyze

    def change_options(snapshot, prepared):
        result = original(snapshot, prepared)
        s.set_options(0.85, 5)
        return result

    monkeypatch.setattr(service, "analyze", change_options)
    run(c)
    assert s.result["text_weight"] == 0.85 and s.result["playlist_size_requested"] == 5


def test_repreparing_changed_english_invalidates_export(config, monkeypatch):
    service, c, s, encoder = ready(config, monkeypatch)
    run(c)
    s.set_english("a manual version")
    run(c)
    old = s.prepared
    translated = replace(
        old, effective_english_text="a machine version", english_source="translation"
    )
    assert s.accept_english(s.text_revision, s.english_revision, translated)
    assert s.result is None
    with pytest.raises(RetrievalError):
        s.exportable(service.store.manifest["build_id"])


def test_export_and_cached_query_ids(config, monkeypatch, tmp_path):
    service, c, s, encoder = ready(config, monkeypatch)
    run(c)
    before = encoder.forward_count
    run(c)
    assert encoder.forward_count == before
    result = s.exportable(service.store.manifest["build_id"])
    paths = export_playlist(result, tmp_path / "中文歌單.json")
    assert paths[1].read_bytes().startswith(b"\xef\xbb\xbf")
    assert result["translation_revision"] is None and result["backend"] == "clap"
    import pandas as pd

    ratings = pd.read_csv(paths[2], keep_default_na=False, encoding="utf-8-sig")
    assert (ratings["music_similarity_1_to_5"] == "").all()
    assert len(result["results"]) == len(set(r["track_id"] for r in result["results"]))
