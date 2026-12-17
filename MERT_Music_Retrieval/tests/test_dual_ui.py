from conftest_clap import setup_clap

from music_retrieval.clap_index_builder import build_index
from music_retrieval.translation import EnglishPreparation
from music_retrieval.ui import create_app


def test_tabs_preserve_separate_queries_and_clap_export(small_index, monkeypatch):
    config, _, mert_runtime = small_index
    encoder = setup_clap(config, monkeypatch)
    build_index(config)
    app = create_app(config)
    assert app.retrieval_controller is not None and app.clap_controller is not None
    labels = [
        c["props"].get("label") for c in app.config["components"] if c["type"] in ("tab", "tabitem")
    ]
    assert labels == ["相似歌曲搜尋", "歌曲與文字產生歌單"]
    fns = {f.fn.__name__: f.fn for f in app.fns.values() if f.fn}
    token = "both-use-the-same-token-for-isolation-test"
    path = str(config.path("audio_root") / "000/000002.mp3")
    fns["upload"](path, token)
    app.retrieval_controller.analyze(token)
    mert_result = app.retrieval_controller.session(token).result
    fns["clap_upload"](path, token)
    fns["clap_original_changed"]("soft music without vocals", "en", token)
    job, _ = fns["clap_begin"](token)
    completed = app.clap_controller.work(token, job)
    outputs = fns["clap_render"](token, completed)
    assert len(outputs) == 5 + 3 * config.data["playlist"]["max_size"]
    assert "3 首" in outputs[0] and "候選不足" in outputs[0]
    assert outputs[1] == "soft music without vocals"
    assert app.retrieval_controller.session(token).result is mert_result
    count = encoder.forward_count
    fns["clap_options_changed"](1.0, 5, token)
    assert encoder.forward_count == count
    downloads, _ = fns["clap_export"](token)
    assert len(downloads) == 3
    fns["clap_original_changed"]("different request", "en", token)
    assert fns["clap_export"](token)[0] is None
    assert app.retrieval_controller.session(token).result is mert_result


def test_programmatic_english_preparation_does_not_become_manual(config, monkeypatch):
    setup_clap(config, monkeypatch)
    build_index(config)
    app = create_app(config)  # MERT missing must not block CLAP.
    assert app.retrieval_controller is None and app.clap_controller is not None
    fns = {f.fn.__name__: f.fn for f in app.fns.values() if f.fn}
    token = "clap-only"
    fns["clap_upload"](str(config.path("audio_root") / "000/000002.mp3"), token)
    fns["clap_original_changed"]("柔和鋼琴", "zh", token)
    service = app.clap_controller.service

    def translated(text, language):
        return EnglishPreparation(
            text, language, "zh", "soft piano", "soft piano", "translation", "e" * 40, "config"
        )

    monkeypatch.setattr(service.translation, "prepare_english", translated)
    job, _ = fns["clap_prepare_begin"](token)
    completion = app.clap_controller.work(token, job)
    rendered = fns["clap_render_english"](token, completion)
    session = app.clap_controller.session(token)
    assert rendered[1] == "soft piano"
    assert session.prepared.english_source == "translation"
    job, _ = fns["clap_begin"](token)
    app.clap_controller.work(token, job)
    fns["clap_english_changed"]("a manual version", token)
    assert session.prepared.english_source == "manual_override"
    job, _ = fns["clap_begin"](token)
    app.clap_controller.work(token, job)
    job, _ = fns["clap_prepare_begin"](token)
    completion = app.clap_controller.work(token, job)
    rendered = fns["clap_render_english"](token, completion)
    assert session.result is None
    assert rendered[1] == "soft piano" and session.prepared.english_source == "translation"
    assert rendered[5]["visible"] is False


def test_missing_clap_weights_and_index_leave_mert_functional(small_index):
    config, _, _ = small_index
    app = create_app(config)
    assert app.retrieval_controller is not None
    assert app.clap_controller is None
