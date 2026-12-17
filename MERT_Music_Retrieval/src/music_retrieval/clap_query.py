from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clap_audio import load_audio, select_samples, selected_waveform, write_preview
from .clap_index_store import load_index
from .clap_model import get_encoder, text_tokens
from .common import (
    RetrievalError,
    atomic_write,
    canonical,
    digest,
    file_hash,
    now,
    validate_vectors,
)
from .extension_config import extension_path
from .model_manager import INFERENCE_LOCK
from .model_snapshots import audio_identity, text_identity
from .playlist import calibrate, fuse
from .translation import EnglishPreparation, TranslationService, require_text


@dataclass
class ClapSource:
    path: Path
    sha256: str
    audio: object


class ClapQueryService:
    def __init__(self, config, index=None):
        self.config = config
        self.store = load_index(config, index)
        self.lock = self.store.manifest["model_lock"]
        cfg = config.data["clap"]
        if cfg["model_id"] != self.lock["model_id"] or (
            cfg["revision"] and cfg["revision"] != self.lock["revision"]
        ):
            raise RetrievalError("CLAP 模型設定與索引 checkpoint 不一致")
        self.audio_definition, self.audio_hash = audio_identity(config, self.lock)
        if self.audio_hash != self.store.manifest["audio_feature_config_hash"]:
            raise RetrievalError(
                "CLAP 音訊索引與目前前處理／數值依賴不相容，請還原相容環境或重建 CLAP 索引"
            )
        self.text_definition, self.text_hash = text_identity(config, self.lock)
        self.audio_cache = extension_path(config, "clap", "audio_cache")
        self.text_cache = extension_path(config, "clap", "text_cache")
        self.translation = TranslationService(config)
        self.rows = {int(row.track_id): i for i, row in self.store.tracks.iterrows()}

    def upload(self, path):
        path = Path(path).resolve()
        sha = file_hash(path)
        audio = load_audio(path, self.config.audio)
        if file_hash(path) != sha:
            raise RetrievalError("CLAP 音檔在讀取期間改變，請重新上傳")
        return ClapSource(path, sha, audio)

    def audio_key(self, source, selection):
        return digest(
            {
                "backend": "clap_audio",
                "source_sha256": source.sha256,
                "start_sample_48k": selection.start,
                "end_sample_48k": selection.end,
                "audio_feature_config_hash": self.audio_hash,
            }
        )

    def text_key(self, english):
        return digest(
            {
                "backend": "clap_text",
                "effective_english_text": english,
                "text_feature_config_hash": self.text_hash,
            }
        )

    @staticmethod
    def _cached(path, key):
        try:
            with np.load(path, allow_pickle=False) as z:
                vector = z["vector"]
                info = json.loads(str(z["info"].item()))
            validate_vectors(vector, (512,))
            return vector if info["key"] == key else None
        except Exception:
            return None

    @staticmethod
    def _save(path, key, vector):
        validate_vectors(vector, (512,))
        atomic_write(
            path,
            lambda f: np.savez_compressed(
                f, vector=vector, info=np.array(canonical({"key": key, "timestamp": now()}))
            ),
        )

    def audio_features(self, source, selection):
        key = self.audio_key(source, selection)
        path = self.audio_cache / "features" / f"{key}.npz"
        if not source.path.is_file() or file_hash(source.path) != source.sha256:
            raise RetrievalError("CLAP 原始檔已變更或遺失，請重新上傳")
        with INFERENCE_LOCK:
            cached = self._cached(path, key) if path.is_file() else None
            if cached is not None:
                return cached, key, True
            waveform = selected_waveform(source.audio, selection, self.config.audio)
            vector = get_encoder(self.config, self.lock).encode_audio_clip(waveform)
            self._save(path, key, vector)
            return vector, key, False

    def text_features(self, english):
        english = require_text(english)
        _, count, maximum = text_tokens(self.config, self.lock, english)
        key = self.text_key(english)
        path = self.text_cache / "features" / f"{key}.npz"
        with INFERENCE_LOCK:
            cached = self._cached(path, key) if path.is_file() else None
            if cached is not None:
                return cached, key, True, count, maximum
            vector = get_encoder(self.config, self.lock).encode_english_text(english)
            self._save(path, key, vector)
            return vector, key, False, count, maximum

    def preview(self, source, start):
        selection = select_samples(len(source.audio.waveform), start)
        waveform = selected_waveform(source.audio, selection, self.config.audio)
        path = self.audio_cache / "previews" / f"{self.audio_key(source, selection)}.wav"
        if not path.is_file():
            write_preview(path, waveform)
        return path, selection

    def candidate_preview(self, track_id):
        if track_id not in self.rows:
            raise RetrievalError("CLAP 候選 ID 不存在")
        row = self.store.tracks.iloc[self.rows[track_id]]
        source_path = self.config.path("audio_root") / row.audio_relpath
        if not source_path.is_file() or file_hash(source_path) != row.file_sha256:
            raise RetrievalError(f"候選 {track_id} 原始音檔已變更或遺失")
        path = self.audio_cache / "candidates" / f"{row.file_sha256}_{self.audio_hash}.wav"
        if not path.is_file():
            audio = load_audio(source_path, self.config.audio)
            selection = select_samples(len(audio.waveform))
            if abs(selection.duration - row.used_duration_sec) > 1 / 48000:
                raise RetrievalError("CLAP 候選解碼長度與建庫不一致")
            write_preview(path, selected_waveform(audio, selection, self.config.audio))
        return path

    def analyze(self, snapshot, prepared=None):
        started = time.perf_counter()
        prepared = (
            prepared
            or snapshot.prepared
            or self.translation.prepare_english(snapshot.original_text, snapshot.language)
        )
        text_started = time.perf_counter()
        if snapshot.text_vector is not None and snapshot.text_key == self.text_key(
            prepared.effective_english_text
        ):
            text_vector, text_key, text_hit = snapshot.text_vector, snapshot.text_key, True
            _, count, maximum = text_tokens(self.config, self.lock, prepared.effective_english_text)
        else:
            text_vector, text_key, text_hit, count, maximum = self.text_features(
                prepared.effective_english_text
            )
        text_seconds = time.perf_counter() - text_started
        audio_started = time.perf_counter()
        if snapshot.audio_vector is not None:
            audio_vector, audio_key, audio_hit = snapshot.audio_vector, snapshot.audio_key, True
        else:
            audio_vector, audio_key, audio_hit = self.audio_features(
                snapshot.source, snapshot.selection
            )
        audio_seconds = time.perf_counter() - audio_started
        score_started = time.perf_counter()
        audio_scores = (
            snapshot.audio_scores
            if snapshot.audio_scores is not None
            else np.asarray(self.store.embeddings @ audio_vector, dtype=np.float32)
        )
        text_scores = (
            snapshot.text_scores
            if snapshot.text_scores is not None and snapshot.text_key == text_key
            else np.asarray(self.store.embeddings @ text_vector, dtype=np.float32)
        )
        mask = ~np.isin(self.store.track_ids, snapshot.exclude_ids)
        base = calibrate(
            self.store.track_ids[mask],
            audio_scores[mask],
            text_scores[mask],
            self.config.data["playlist"]["score_std_epsilon"],
        )
        return PlaylistAnalysis(
            snapshot.source,
            snapshot.selection,
            prepared,
            audio_vector,
            text_vector,
            audio_key,
            text_key,
            audio_scores,
            text_scores,
            base,
            digest(
                {
                    "audio_key": audio_key,
                    "text_key": text_key,
                    "index_build_id": self.store.manifest["build_id"],
                    "candidate_ids": base.track_ids.tolist(),
                }
            ),
            {
                "translation": prepared.translation_seconds,
                "audio_features": audio_seconds,
                "text_features": text_seconds,
                "base_scores": time.perf_counter() - score_started,
                "analysis_total": time.perf_counter() - started,
            },
            {"audio": audio_hit, "text": text_hit},
            count,
            maximum,
            snapshot.exclude_ids,
        )

    def make_result(self, analysis, query_id, text_weight, size):
        cfg = self.config.data["playlist"]
        if type(size) is not int or not cfg["min_size"] <= size <= cfg["max_size"]:
            raise RetrievalError(f"歌單首數須為 {cfg['min_size']}–{cfg['max_size']} 的整數")
        started = time.perf_counter()
        ranked = fuse(analysis.base, text_weight, size)
        for row in ranked:
            track = self.store.tracks.iloc[self.rows[row["track_id"]]]
            row.update(
                title=str(track.title),
                artist=str(track.artist),
                genre_top=str(track.genre_top),
                audio_relpath=str(track.audio_relpath),
                file_sha256=str(track.file_sha256),
                candidate_start_sample_48k=0,
                candidate_end_sample_48k=round(float(track.used_duration_sec) * 48000),
                used_duration_sec=float(track.used_duration_sec),
            )
        return {
            "schema_version": "1.0",
            "backend": "clap",
            "task": "playlist",
            "query_id": query_id,
            "source_name": analysis.source.path.name,
            "source_sha256": analysis.source.sha256,
            "start_sample_48k": analysis.selection.start,
            "end_sample_48k": analysis.selection.end,
            "sample_rate": 48000,
            "used_duration_sec": analysis.selection.duration,
            **analysis.prepared.to_dict(),
            "clap_revision": self.lock["revision"],
            "audio_feature_config_hash": self.audio_hash,
            "text_feature_config_hash": self.text_hash,
            "index_build_id": self.store.manifest["build_id"],
            "fusion_method": "per_query_zscore_v1",
            "text_weight": text_weight,
            "playlist_size_requested": size,
            "playlist_size_returned": len(ranked),
            "calibration": analysis.base.calibration,
            "base_scores_key": analysis.base_key,
            "timestamp": now(),
            "timings_seconds": {**analysis.timings, "ranking": time.perf_counter() - started},
            "feature_cache_hits": analysis.cache_hits,
            "text_token_count": analysis.text_token_count,
            "text_token_limit": analysis.text_token_limit,
            "exclude_track_ids": list(analysis.exclude_ids),
            "candidate_content": "FMA Small excerpts, at most 30 seconds; not full commercial songs",
            "results": ranked,
        }

    def generate(
        self,
        source,
        start,
        original_text,
        language="auto",
        text_weight=0.5,
        size=10,
        english_override=None,
        exclude_ids=(),
    ):
        session = ClapSession(self.config)
        session.set_audio(source, start)
        session.set_original(original_text, language)
        if english_override is not None:
            session.set_english(english_override)
        session.set_options(text_weight, size)
        snapshot = session.snapshot(exclude_ids)
        analysis = self.analyze(snapshot)
        session.commit(snapshot, analysis, self)
        return session.exportable(self.store.manifest["build_id"])


@dataclass(frozen=True)
class PlaylistSnapshot:
    generation: int
    text_revision: int
    english_revision: int
    source: ClapSource
    selection: object
    original_text: str
    language: str
    prepared: EnglishPreparation | None
    query_id: str
    audio_vector: object = None
    audio_key: str | None = None
    text_vector: object = None
    text_key: str | None = None
    audio_scores: object = None
    text_scores: object = None
    exclude_ids: tuple = ()


@dataclass
class PlaylistAnalysis:
    source: ClapSource
    selection: object
    prepared: EnglishPreparation
    audio_vector: np.ndarray
    text_vector: np.ndarray
    audio_key: str
    text_key: str
    audio_scores: np.ndarray
    text_scores: np.ndarray
    base: object
    base_key: str
    timings: dict
    cache_hits: dict
    text_token_count: int
    text_token_limit: int
    exclude_ids: tuple


class ClapSession:
    def __init__(self, config):
        self.mutex = threading.RLock()
        self.config = config
        self.generation = self.text_revision = self.english_revision = 0
        self.source = self.selection = self.prepared = None
        self.original_text = ""
        self.language = config.data["translation"]["default_language"]
        self.text_weight = config.data["playlist"]["default_text_weight"]
        self.size = config.data["playlist"]["default_size"]
        self.audio_vector = self.text_vector = self.audio_scores = self.text_scores = None
        self.audio_key = self.text_key = self.analysis = self.query_id = self.result = None
        self.result_generation = None

    def invalidate(self):
        self.generation += 1
        self.query_id = self.result = self.analysis = self.result_generation = None

    def set_audio(self, source, start=0):
        with self.mutex:
            self.invalidate()
            self.source = source
            self.selection = select_samples(len(source.audio.waveform), start) if source else None
            self.audio_vector = self.audio_key = self.audio_scores = None
            return self.generation

    def change_start(self, start):
        with self.mutex:
            if self.source is None:
                raise RetrievalError("請先上傳 CLAP 參考音樂")
            selection = select_samples(len(self.source.audio.waveform), start)
            if selection != self.selection:
                self.set_audio(self.source, start)
            return selection

    def set_original(self, text, language):
        from .translation import language_of, normalize_text

        value = normalize_text(text)
        language_of(value, language)
        with self.mutex:
            if value != self.original_text or language != self.language:
                self.invalidate()
                self.text_revision += 1
                self.english_revision += 1
                self.original_text, self.language = value, language
                self.prepared = self.text_vector = self.text_key = self.text_scores = None

    def set_english(self, text):
        from .translation import language_of, normalize_text

        value = normalize_text(text)
        with self.mutex:
            if self.prepared is not None and value == self.prepared.effective_english_text:
                return
            self.invalidate()
            self.english_revision += 1
            self.text_vector = self.text_key = self.text_scores = None
            previous = self.prepared
            self.prepared = (
                EnglishPreparation(
                    self.original_text,
                    self.language,
                    language_of(self.original_text, self.language),
                    previous.translated_english if previous else None,
                    value,
                    "manual_override",
                    previous.translation_revision if previous else None,
                    previous.translation_config_hash if previous else None,
                )
                if value
                else None
            )

    def set_options(self, weight, size):
        from .playlist import calibrate, fuse

        # Validate even before a query exists; no model access.
        fuse(
            calibrate(np.array([], np.int64), np.array([], np.float32), np.array([], np.float32)),
            weight,
            size,
        )
        p = self.config.data["playlist"]
        if not p["min_size"] <= size <= p["max_size"]:
            raise RetrievalError(f"歌單首數須為 {p['min_size']}–{p['max_size']}")
        with self.mutex:
            self.text_weight, self.size = weight, size

    def snapshot(self, exclude_ids=()):
        from .translation import language_of

        with self.mutex:
            if self.source is None or self.selection is None:
                raise RetrievalError("請先上傳並選取 CLAP 參考音樂")
            require_text(self.original_text)
            language_of(self.original_text, self.language)
            if self.prepared is not None:
                require_text(self.prepared.effective_english_text)
            if self.query_id is None:
                self.query_id = uuid.uuid4().hex
            return PlaylistSnapshot(
                self.generation,
                self.text_revision,
                self.english_revision,
                self.source,
                self.selection,
                self.original_text,
                self.language,
                self.prepared,
                self.query_id,
                self.audio_vector,
                self.audio_key,
                self.text_vector,
                self.text_key,
                self.audio_scores,
                self.text_scores,
                tuple(exclude_ids),
            )

    def accept_english(self, text_revision, english_revision, prepared):
        with self.mutex:
            if (text_revision, english_revision) != (self.text_revision, self.english_revision):
                return False
            previous = self.prepared
            fields = (
                "original_text",
                "language_mode",
                "effective_english_text",
                "english_source",
                "translated_english",
                "translation_revision",
                "translation_config_hash",
            )
            if previous is not None and any(
                getattr(previous, k) != getattr(prepared, k) for k in fields
            ):
                self.invalidate()
                self.english_revision += 1
                if previous.effective_english_text != prepared.effective_english_text:
                    self.text_vector = self.text_scores = self.text_key = None
            self.prepared = prepared
            return True

    def commit(self, snapshot, analysis, service):
        with self.mutex:
            if snapshot.generation != self.generation:
                return False
            self.prepared = analysis.prepared
            for name in (
                "audio_vector",
                "audio_key",
                "text_vector",
                "text_key",
                "audio_scores",
                "text_scores",
            ):
                setattr(self, name, getattr(analysis, name))
            self.analysis = analysis
            self.result = service.make_result(
                analysis, snapshot.query_id, self.text_weight, self.size
            )
            self.result_generation = self.generation
            return True

    def rerank(self, service, weight, size):
        with self.mutex:
            try:
                self.set_options(weight, size)
            except RetrievalError:
                self.result = None
                raise
            if self.analysis is None or self.result_generation != self.generation:
                raise RetrievalError("輸入尚未分析或已改變，請先重新產生歌單")
            self.result = service.make_result(
                self.analysis, self.query_id, self.text_weight, self.size
            )
            return self.result

    def exportable(self, build_id):
        with self.mutex:
            if (
                self.result is None
                or self.result_generation != self.generation
                or self.result["index_build_id"] != build_id
            ):
                raise RetrievalError("CLAP 歌單已失效，請重新產生後匯出")
            if (
                self.prepared is None
                or self.result["effective_english_text"] != self.prepared.effective_english_text
            ):
                raise RetrievalError("有效英文已改變，請重新產生歌單")
            if (
                self.result["text_weight"] != self.text_weight
                or self.result["playlist_size_requested"] != self.size
            ):
                raise RetrievalError("歌單設定已變更，請重新排名後匯出")
            return json.loads(canonical(self.result))
