import json
import threading

import pytest

from music_retrieval.common import RetrievalError
from music_retrieval.evaluation import export_result
from music_retrieval.query import QueryService, clear_cache
from music_retrieval.ui import UiController


def get_source(config, service):
    return service.upload(config.path("audio_root") / "000/000002.mp3")


def test_cache_layer_switch_no_forward_and_export(small_index, tmp_path):
    config, result, runtime = small_index
    service = QueryService(config)
    controller = UiController(service)
    session = controller.session("test")
    session.invalidate(get_source(config, service))
    completed = controller.analyze("test")
    assert completed["accepted"]
    forwards = runtime.forward_count
    original_id = session.result["query_id"]
    for layer in (0, 5, 12, 3):
        session.rerank(service, layer)
        assert session.result["query_id"] == original_id
    assert runtime.forward_count == forwards
    controller.analyze("test")
    assert runtime.forward_count == forwards
    paths = export_result(
        session.exportable(service.store.manifest["build_id"]), tmp_path / "中文.json"
    )
    assert paths[1].read_bytes().startswith(b"\xef\xbb\xbf")
    assert json.loads(paths[0].read_text(encoding="utf-8"))["source_name"] == "000002.mp3"
    import pandas as pd

    ratings = pd.read_csv(paths[2], encoding="utf-8-sig", keep_default_na=False)
    assert (ratings["overall_similarity_1_to_5"] == "").all()
    assert session.result["results"][0]["score"] > 0.9999


def test_changed_start_invalidates_features_and_export(small_index):
    from conftest import make_audio

    config, _, runtime = small_index
    path = make_audio(config, 22, seconds=31)
    service = QueryService(config)
    controller = UiController(service)
    session = controller.session("test")
    session.invalidate(service.upload(path))
    controller.analyze("test")
    count = runtime.forward_count
    session.change_start(0.5)
    with pytest.raises(RetrievalError):
        session.rerank(service, 6)
    with pytest.raises(RetrievalError):
        session.exportable(service.store.manifest["build_id"])
    assert runtime.forward_count == count


def test_running_old_query_cannot_overwrite_new_upload(small_index, monkeypatch):
    config, _, runtime = small_index
    service = QueryService(config)
    controller = UiController(service)
    session = controller.session("test")
    first = get_source(config, service)
    second = service.upload(config.path("audio_root") / "000/000006.mp3")
    session.invalidate(first)
    entered = threading.Event()
    release = threading.Event()
    original = service.features

    def delayed(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(service, "features", delayed)
    completed = []
    worker = threading.Thread(target=lambda: completed.append(controller.analyze("test")))
    worker.start()
    assert entered.wait(10)
    session.invalidate(second)
    release.set()
    worker.join(10)
    assert not worker.is_alive()
    assert completed[0]["accepted"] is False
    assert session.source is second and session.result is None and session.vectors is None


def test_feature_mismatch_rejected_before_model(small_index):
    config, _, runtime = small_index
    config.audio["min_segment_seconds"] = 0.5
    count = runtime.forward_count
    with pytest.raises(RetrievalError, match="不相容"):
        QueryService(config)
    assert runtime.forward_count == count


def test_clear_cache_preserves_models_indexes_and_evaluations(small_index):
    config, _, runtime = small_index
    service = QueryService(config)
    source = get_source(config, service)
    result = service.analyze(source, 0, 12)
    preview, _ = service.preview(source, 0)
    exports = export_result(result, config.path("evaluation_dir") / "test.json")
    report = clear_cache(config)
    assert report["cleared_files"] == 2
    assert not preview.exists()
    assert config.lock_path.exists()
    assert (config.path("index_root") / "CURRENT").exists()
    assert all(path.exists() for path in exports)


def test_create_gradio_app_without_model_forward(small_index):
    from music_retrieval.ui import create_app

    config, _, runtime = small_index
    count = runtime.forward_count
    app = create_app(config)
    assert app.retrieval_controller.service.store.manifest["status"] == "ready"
    assert runtime.forward_count == count
    assert len(app.config["dependencies"]) >= 8
