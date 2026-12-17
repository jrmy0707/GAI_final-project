from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RetrievalError, digest, file_hash, read_json, validate_vectors
from .extension_config import extension_path


@dataclass
class ClapIndex:
    directory: Path
    manifest: dict
    embeddings: np.ndarray
    track_ids: np.ndarray
    tracks: pd.DataFrame


def validate_directory(directory, require_ready=True):
    directory = Path(directory).resolve()
    try:
        m = read_json(directory / "manifest.json")
        if (
            m.get("backend") != "clap"
            or m.get("task") != "playlist"
            or m.get("schema_version") != "1.0"
        ):
            raise RetrievalError("此目錄不是 CLAP playlist 索引；不能混用 MERT 索引")
        if require_ready and m["status"] != "ready":
            raise RetrievalError("CLAP 只載入 ready 索引")
        if (
            m["audio_feature_config_hash"] != digest(m["audio_feature_definition"])
            or m["projection_dim"] != 512
        ):
            raise RetrievalError("CLAP 特徵識別／projection 不一致")
        n = m["success_count"]
        if n < 1 or n + m["failure_count"] != m["candidate_count"]:
            raise RetrievalError("CLAP 候選結果不完整或沒有有效歌曲")
        for name in ("embeddings.npy", "track_ids.npy", "tracks.csv", "failures.jsonl"):
            if file_hash(directory / name) != m["files"][name]["sha256"]:
                raise RetrievalError(f"CLAP checksum 錯誤：{name}")
        vectors = np.load(directory / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        ids = np.load(directory / "track_ids.npy", allow_pickle=False)
        validate_vectors(vectors, (n, 512))
        if ids.dtype != np.int64 or ids.shape != (n,) or (n > 1 and not np.all(np.diff(ids) > 0)):
            raise RetrievalError("CLAP track IDs 須為排序、唯一 int64")
        for name, value in (("embeddings.npy", vectors), ("track_ids.npy", ids)):
            if m["files"][name]["shape"] != list(value.shape) or m["files"][name]["dtype"] != str(
                value.dtype
            ):
                raise RetrievalError("CLAP manifest shape／dtype 錯誤")
        tracks = pd.read_csv(directory / "tracks.csv", encoding="utf-8-sig", keep_default_na=False)
        required = {
            "track_id",
            "row_index",
            "title",
            "artist",
            "genre_top",
            "audio_relpath",
            "file_sha256",
            "source_duration_sec",
            "used_duration_sec",
        }
        if not required.issubset(tracks.columns) or len(tracks) != n:
            raise RetrievalError("CLAP tracks.csv 不完整")
        if not np.array_equal(ids, tracks.track_id.to_numpy()) or not np.array_equal(
            tracks.row_index.to_numpy(), np.arange(n)
        ):
            raise RetrievalError("CLAP 向量／ID／CSV 列對應錯誤")
        for row in tracks.itertuples():
            rel = Path(row.audio_relpath)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not re.fullmatch(r"[a-f0-9]{64}", row.file_sha256)
            ):
                raise RetrievalError("CLAP 音檔路徑或 SHA256 錯誤")
            if not 0 < row.used_duration_sec <= 30 or row.source_duration_sec <= 0:
                raise RetrievalError("CLAP 使用長度錯誤")
        failures = [
            json.loads(line)
            for line in (directory / "failures.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        failed = [x["track_id"] for x in failures]
        if (
            len(failed) != m["failure_count"]
            or len(set(failed)) != len(failed)
            or sorted(ids.tolist() + failed) != m["candidate_track_ids"]
        ):
            raise RetrievalError("CLAP 成功／失敗 ID 與候選範圍不一致")
        if m["model_lock"]["revision"] != m["audio_feature_definition"]["revision"]:
            raise RetrievalError("CLAP 模型快照與音訊特徵版本不一致")
        return ClapIndex(directory, m, vectors, ids, tracks)
    except RetrievalError:
        raise
    except (OSError, KeyError, ValueError, TypeError) as e:
        raise RetrievalError(f"CLAP 索引不完整或損壞：{e}") from e


def load_index(config, directory=None):
    if directory is None:
        root = extension_path(config, "clap", "index_root")
        if not (root / "CURRENT").is_file():
            raise RetrievalError(
                "尚無 CLAP ready 索引，請執行 build-index --backend clap --limit 20"
            )
        name = (root / "CURRENT").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"clap_[a-zA-Z0-9_-]+", name):
            raise RetrievalError("CLAP CURRENT 格式錯誤")
        directory = root / name
    return validate_directory(directory)
