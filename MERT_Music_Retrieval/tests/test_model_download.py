import hashlib
from types import SimpleNamespace

import pytest

from music_retrieval.common import ModelError
from music_retrieval.model_download import download_pinned_weight


def test_pinned_range_download_checks_bytes_and_reuses_cache(tmp_path, monkeypatch):
    from music_retrieval import model_download

    payload = b"official weight" * 200000
    checksum = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        model_download,
        "get_hf_file_metadata",
        lambda _: SimpleNamespace(etag=checksum, size=len(payload)),
    )
    calls = []

    class Response:
        status_code = 206

        def __init__(self, start, end):
            self.data = payload[start : end + 1]
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, _):
            yield self.data

    def get(url, headers, **kwargs):
        assert "a" * 40 in url
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        calls.append(start)
        return Response(start, end)

    monkeypatch.setattr(model_download.requests, "get", get)
    part = tmp_path / "range_parts" / checksum / "000000000000.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(payload[: 2 * 1024 * 1024])
    target = download_pinned_weight("test/model", "a" * 40, "pytorch_model.bin", tmp_path)
    assert target.read_bytes() == payload and calls == [2 * 1024 * 1024]
    calls.clear()
    assert download_pinned_weight("test/model", "a" * 40, "pytorch_model.bin", tmp_path) == target
    assert calls == []


def test_range_download_never_publishes_wrong_checksum(tmp_path, monkeypatch):
    from music_retrieval import model_download

    monkeypatch.setattr(
        model_download, "get_hf_file_metadata", lambda _: SimpleNamespace(etag="f" * 64, size=3)
    )
    part = tmp_path / "range_parts" / ("f" * 64) / "000000000000.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"bad")
    with pytest.raises(ModelError, match="SHA256"):
        download_pinned_weight("test/model", "a" * 40, "pytorch_model.bin", tmp_path)
    assert not list(tmp_path.rglob("pytorch_model.bin"))
