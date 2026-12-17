from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RetrievalError, digest, file_hash, read_json, validate_vectors


@dataclass
class IndexStore:
    directory: Path
    manifest: dict
    embeddings: np.ndarray
    track_ids: np.ndarray
    tracks: pd.DataFrame


def validate_directory(directory: Path, require_ready=True) -> IndexStore:
    directory = Path(directory).resolve()
    try:
        manifest = read_json(directory / "manifest.json")
        if manifest["schema_version"] != "1.0" or (require_ready and manifest["status"] != "ready"):
            raise RetrievalError("只可載入 schema 1.0 的 ready 索引")
        if manifest["feature_config_hash"] != digest(manifest["feature_definition"]):
            raise RetrievalError("manifest 特徵設定 hash 不一致")
        n = manifest["success_count"]
        if n < 1 or n + manifest["failure_count"] != manifest["candidate_count"]:
            raise RetrievalError("候選成功／失敗數不一致或沒有成功歌曲")
        for name in ("embeddings.npy", "track_ids.npy", "tracks.csv", "failures.jsonl"):
            info = manifest["files"][name]
            if file_hash(directory / name) != info["sha256"]:
                raise RetrievalError(f"索引 checksum 錯誤：{name}")
        embeddings = np.load(directory / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        ids = np.load(directory / "track_ids.npy", allow_pickle=False)
        validate_vectors(embeddings, (n, 13, 768))
        if ids.dtype != np.int64 or ids.shape != (n,) or (n > 1 and not np.all(np.diff(ids) > 0)):
            raise RetrievalError("track_ids 必須為排序且唯一的 int64")
        for name, arr in (("embeddings.npy", embeddings), ("track_ids.npy", ids)):
            info = manifest["files"][name]
            if info["shape"] != list(arr.shape) or info["dtype"] != str(arr.dtype):
                raise RetrievalError(f"manifest shape／dtype 錯誤：{name}")
        tracks = pd.read_csv(directory / "tracks.csv", encoding="utf-8-sig", keep_default_na=False)
        required = {
            "track_id",
            "title",
            "artist",
            "genre_top",
            "audio_relpath",
            "file_sha256",
            "source_duration_sec",
            "used_duration_sec",
            "row_index",
        }
        if not required.issubset(tracks.columns) or len(tracks) != n:
            raise RetrievalError("tracks.csv 欄位或筆數錯誤")
        if not np.array_equal(tracks["track_id"].to_numpy(), ids) or not np.array_equal(
            tracks["row_index"].to_numpy(), np.arange(n)
        ):
            raise RetrievalError("CSV／ID／向量 row_index 對應錯誤")
        for row in tracks.itertuples():
            rel = Path(row.audio_relpath)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not re.fullmatch(r"[0-9a-f]{64}", row.file_sha256)
            ):
                raise RetrievalError("非法音檔相對路徑或來源 SHA256")
            if not 0 < row.used_duration_sec <= 30 or row.source_duration_sec <= 0:
                raise RetrievalError("索引音訊使用長度無效")
        failures = [
            __import__("json").loads(line)
            for line in (directory / "failures.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        failed_ids = [x["track_id"] for x in failures]
        if (
            len(failures) != manifest["failure_count"]
            or len(set(failed_ids)) != len(failed_ids)
            or set(failed_ids) & set(ids.tolist())
        ):
            raise RetrievalError("失敗記錄筆數／track ID 不一致")
        candidate_ids = manifest["candidate_track_ids"]
        if (
            candidate_ids != sorted(set(candidate_ids))
            or sorted(ids.tolist() + failed_ids) != candidate_ids
        ):
            raise RetrievalError("成功／失敗 ID 與建庫範圍不一致")
        if (
            manifest["feature_definition"]["revision"] != manifest["model_lock"]["revision"]
            or manifest["feature_definition"]["processor"] != manifest["model_lock"]["processor"]
        ):
            raise RetrievalError("模型快照與特徵定義不一致")
        return IndexStore(directory, manifest, embeddings, ids, tracks)
    except RetrievalError:
        raise
    except (KeyError, ValueError, TypeError, OSError) as e:
        raise RetrievalError(f"索引不可讀或不完整：{directory}：{e}") from e


def load_index(config, directory=None) -> IndexStore:
    if directory is None:
        current = config.path("index_root") / "CURRENT"
        if not current.is_file():
            raise RetrievalError("尚無 ready 索引，請先執行 build-index --limit 20")
        name = current.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"index_[a-zA-Z0-9_-]+", name):
            raise RetrievalError("CURRENT 指標格式錯誤")
        directory = config.path("index_root") / name
    return validate_directory(directory)
