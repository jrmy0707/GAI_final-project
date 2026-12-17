import threading
from pathlib import Path

import httpx

from music_retrieval.common import RetrievalError
from music_retrieval.ui import create_app


def test_ui_callbacks_selection_rerank_export_and_invalidation(small_index):
    config, _, runtime = small_index
    app = create_app(config)
    handlers = {fn.fn.__name__: fn.fn for fn in app.fns.values() if fn.fn}
    token = "callback-test"
    source = config.path("audio_root") / "000/000002.mp3"
    uploaded = handlers["upload"](str(source), token)
    assert len(uploaded) == 19 and uploaded[0] == str(source)
    count = runtime.forward_count
    preview, selection = handlers["preview"](token)
    assert Path(preview).is_file() and "12000" in selection
    assert runtime.forward_count == count
    completed = app.retrieval_controller.analyze(token)
    rendered = handlers["render"](token, completed)
    assert len(rendered) == 12 and "layer 12" in rendered[0]
    assert Path(rendered[2]).is_file()
    count = runtime.forward_count
    switched = handlers["layer_changed"](6, token)
    assert "layer 6" in switched[0] and runtime.forward_count == count
    downloads, message = handlers["export"](token)
    assert len(downloads) == 3 and all(Path(p).exists() for p in downloads)
    handlers["upload"](str(config.path("audio_root") / "000/000006.mp3"), token)
    stale = handlers["render"](token, completed)
    assert all(isinstance(item, dict) and item.get("__type__") == "update" for item in stale)
    assert handlers["export"](token)[0] is None
    assert "請先" in handlers["layer_changed"](3, token)[0]
    assert runtime.forward_count == count


def test_local_gradio_server_http(small_index):
    config, _, runtime = small_index
    app = create_app(config)
    try:
        _, url, share_url = app.launch(
            server_name="127.0.0.1",
            server_port=None,
            share=False,
            prevent_thread_lock=True,
            quiet=True,
            inbrowser=False,
            ssr_mode=False,
        )
        with httpx.Client(trust_env=False, timeout=15) as client:
            page = client.get(url)
            assert page.status_code == 200
            response = client.get(url + "config")
            assert response.status_code == 200
            assert response.json()["enable_queue"]
        assert share_url is None
    finally:
        app.close()


def test_stale_failed_upload_cannot_clear_new_results(small_index, monkeypatch):
    config, _, _ = small_index
    app = create_app(config)
    handlers = {fn.fn.__name__: fn.fn for fn in app.fns.values() if fn.fn}
    controller = app.retrieval_controller
    original = controller.service.upload
    entered = threading.Event()
    release = threading.Event()

    def delayed(path):
        if path == "delayed_bad_file.wav":
            entered.set()
            assert release.wait(10)
            raise RetrievalError("delayed decode failure")
        return original(path)

    monkeypatch.setattr(controller.service, "upload", delayed)
    old_outputs = []
    worker = threading.Thread(
        target=lambda: old_outputs.append(handlers["upload"]("delayed_bad_file.wav", "race"))
    )
    worker.start()
    assert entered.wait(10)
    path = config.path("audio_root") / "000/000002.mp3"
    handlers["upload"](str(path), "race")
    controller.analyze("race")
    release.set()
    worker.join(10)
    assert not worker.is_alive()
    assert controller.session("race").result is not None
    assert all(
        isinstance(item, dict) and item.get("__type__") == "update" for item in old_outputs[0]
    )
