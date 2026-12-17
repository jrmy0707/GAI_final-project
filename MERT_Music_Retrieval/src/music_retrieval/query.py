from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import (
    AudioData,
    AudioError,
    Selection,
    load_audio,
    select_samples,
    selected_waveform,
    write_preview,
)
from .common import (
    RetrievalError,
    atomic_write,
    canonical,
    digest,
    file_hash,
    now,
    validate_vectors,
)
from .config import feature_identity
from .embedding import extract_all_layers
from .index_store import load_index
from .search import search


@dataclass
class Source:
    path: Path
    sha256: str
    audio: AudioData


class QueryService:
    def __init__(self, config, index=None):
        self.config = config
        self.store = load_index(config, index)
        self.lock = self.store.manifest["model_lock"]
        if config.model["id"] != self.lock["model_id"] or (
            config.model["revision"] and config.model["revision"] != self.lock["revision"]
        ):
            raise RetrievalError("模型設定與索引快照不一致，請切換相容設定或重建索引")
        self.definition, self.feature_hash = feature_identity(config, self.lock)
        if self.feature_hash != self.store.manifest["feature_config_hash"]:
            raise RetrievalError(
                "索引與目前前處理／套件版本不相容；請使用索引記錄的環境，或重建索引"
            )
        self.cache = config.path("query_cache")
        for folder in ("features", "previews", "candidates"):
            (self.cache / folder).mkdir(parents=True, exist_ok=True)

    def upload(self, path):
        path = Path(path).resolve()
        before = file_hash(path)
        audio = load_audio(path, self.config.audio)
        if before != file_hash(path):
            raise AudioError("音檔讀取期間內容變更，請重新上傳")
        return Source(path, before, audio)

    def key(self, source, selection):
        return digest(
            {
                "source_sha256": source.sha256,
                "start_sample_24k": selection.start,
                "end_sample_24k": selection.end,
                "feature_config_hash": self.feature_hash,
            }
        )

    def preview(self, source, start):
        selection = select_samples(len(source.audio.waveform), start)
        waveform = selected_waveform(source.audio, selection, self.config.audio)
        path = self.cache / "previews" / f"{self.key(source, selection)}.wav"
        if not path.is_file():
            write_preview(path, waveform)
        return path, selection

    def features(self, source, selection):
        from .model import INFERENCE_LOCK, get_runtime

        key = self.key(source, selection)
        cache_path = self.cache / "features" / f"{key}.npz"
        if not source.path.is_file() or file_hash(source.path) != source.sha256:
            raise AudioError("原始音檔已變更或不存在，請重新上傳")
        # Recheck inside the global inference lock: simultaneous identical queries
        # share the first completed feature cache, and no model work overlaps.
        with INFERENCE_LOCK:
            if cache_path.is_file():
                try:
                    with np.load(cache_path, allow_pickle=False) as z:
                        vectors = z["vectors"]
                        info = json.loads(str(z["info"].item()))
                    validate_vectors(vectors, (13, 768))
                    if (
                        info["cache_key"] == key
                        and info["feature_config_hash"] == self.feature_hash
                    ):
                        return vectors, True
                except Exception:
                    pass
            if not source.path.is_file() or file_hash(source.path) != source.sha256:
                raise AudioError("原始音檔已變更或不存在，請重新上傳")
            waveform = selected_waveform(source.audio, selection, self.config.audio)
            vectors = extract_all_layers(waveform, self.config, get_runtime(self.config, self.lock))
            info = {"cache_key": key, "feature_config_hash": self.feature_hash, "created_at": now()}
            atomic_write(
                cache_path,
                lambda f: np.savez_compressed(f, vectors=vectors, info=np.array(canonical(info))),
            )
            return vectors, False

    def make_result(
        self,
        source,
        selection,
        vectors,
        layer,
        *,
        query_id=None,
        processing_seconds=0.0,
        cache_hit=False,
        exclude_ids=(),
    ):
        started = time.perf_counter()
        results = search(
            self.store, vectors, layer, self.config.data["retrieval"]["top_k"], exclude_ids
        )
        return {
            "schema_version": "1.0",
            "query_id": query_id or uuid.uuid4().hex,
            "source_name": source.path.name,
            "source_sha256": source.sha256,
            "start_sample_24k": selection.start,
            "end_sample_24k": selection.end,
            "sample_rate": 24000,
            "used_duration_sec": selection.duration,
            "layer": layer,
            "feature_config_hash": self.feature_hash,
            "index_build_id": self.store.manifest["build_id"],
            "timestamp": now(),
            "results": results,
            "processing_seconds": processing_seconds,
            "search_seconds": time.perf_counter() - started,
            "feature_cache_hit": cache_hit,
            "decoder_backend": source.audio.backend,
            "exclude_track_ids": list(exclude_ids),
        }

    def analyze(self, source, start, layer, exclude_ids=()):
        started = time.perf_counter()
        selection = select_samples(len(source.audio.waveform), start)
        vectors, hit = self.features(source, selection)
        return self.make_result(
            source,
            selection,
            vectors,
            layer,
            processing_seconds=time.perf_counter() - started,
            cache_hit=hit,
            exclude_ids=exclude_ids,
        )

    def candidate_preview(self, track_id):
        rows = self.store.tracks.loc[self.store.tracks["track_id"] == track_id]
        if len(rows) != 1:
            raise RetrievalError("候選 track ID 不存在")
        row = rows.iloc[0]
        source_path = self.config.path("audio_root") / row["audio_relpath"]
        if not source_path.is_file() or file_hash(source_path) != row["file_sha256"]:
            raise AudioError(f"候選音檔 {track_id} 已變更或遺失；請還原原始檔或重建索引")
        path = self.cache / "candidates" / f"{row['file_sha256']}_{self.feature_hash}.wav"
        if not path.is_file():
            audio = load_audio(source_path, self.config.audio)
            selection = select_samples(len(audio.waveform))
            if abs(selection.duration - row["used_duration_sec"]) > 1 / 24000:
                raise AudioError("候選解碼長度與建庫不一致")
            write_preview(path, selected_waveform(audio, selection, self.config.audio))
        return path


@dataclass(frozen=True)
class QuerySnapshot:
    generation: int
    source: Source
    selection: Selection
    layer: int
    query_id: str


class QuerySession:
    """Authoritative server-side session; stale work cannot commit or export."""

    def __init__(self):
        self.mutex = threading.RLock()
        self.generation = 0
        self.source = None
        self.selection = None
        self.layer = 12
        self.query_id = None
        self.vectors = None
        self.result = None

    def invalidate(self, source=None, start=0):
        with self.mutex:
            self.generation += 1
            self.source = source
            self.selection = select_samples(len(source.audio.waveform), start) if source else None
            self.query_id = None
            self.vectors = None
            self.result = None
            return self.generation

    def change_start(self, start):
        with self.mutex:
            if self.source is None:
                raise RetrievalError("請先上傳音檔")
            selection = select_samples(len(self.source.audio.waveform), start)
            if selection != self.selection:
                self.invalidate(self.source, start)
            return selection

    def snapshot(self):
        with self.mutex:
            if self.source is None or self.selection is None:
                raise RetrievalError("請先上傳並選取音訊")
            if self.query_id is None:
                self.query_id = uuid.uuid4().hex
            return QuerySnapshot(
                self.generation, self.source, self.selection, self.layer, self.query_id
            )

    def commit(self, snapshot, vectors, result):
        with self.mutex:
            if (
                snapshot.generation != self.generation
                or snapshot.source is not self.source
                or snapshot.selection != self.selection
                or snapshot.layer != self.layer
            ):
                return False
            self.vectors = vectors
            self.result = result
            return True

    def rerank(self, service, layer):
        if type(layer) is not int or not 0 <= layer <= 12:
            raise RetrievalError("layer 必須為 0–12 的整數")
        with self.mutex:
            self.layer = layer
            # Increment generation also invalidates any still-running older-layer
            # analysis; input changes remain the only cause for new features.
            self.generation += 1
            if self.vectors is None:
                self.result = None
                raise RetrievalError("請先按分析／搜尋，切層不會自動執行 MERT")
            self.result = service.make_result(
                self.source,
                self.selection,
                self.vectors,
                layer,
                query_id=self.query_id,
                processing_seconds=self.result["processing_seconds"],
                cache_hit=True,
            )
            return self.result

    def exportable(self, build_id):
        with self.mutex:
            if (
                self.result is None
                or self.result["index_build_id"] != build_id
                or self.result["layer"] != self.layer
            ):
                raise RetrievalError("目前結果已失效，請重新分析後匯出")
            return dict(self.result)


def clear_cache(config):
    root = config.path("query_cache").resolve()
    # Never recursively delete a computed configurable root. Delete ONLY owned
    # generated files in the three documented cache subdirectories.
    protected = [
        config.path(k).resolve()
        for k in ("audio_root", "model_cache", "index_root", "evaluation_dir")
    ]
    if any(root == p or root in p.parents or p in root.parents for p in protected):
        raise RetrievalError("query_cache 與受保護資料路徑重疊，拒絕清除")
    count = 0
    for folder, suffix in (("features", ".npz"), ("previews", ".wav"), ("candidates", ".wav")):
        directory = root / folder
        if directory.is_symlink() or (directory.exists() and directory.resolve().parent != root):
            raise RetrievalError("快取目錄不是預期的專案子目錄")
        if directory.is_dir():
            for path in directory.iterdir():
                if path.is_file() and not path.is_symlink() and path.suffix == suffix:
                    path.unlink()
                    count += 1
    return {
        "cleared_files": count,
        "scope": str(root),
        "subdirectories": ["features", "previews", "candidates"],
    }
