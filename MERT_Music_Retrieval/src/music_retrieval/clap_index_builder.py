from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from tqdm import tqdm

from .clap_audio import load_audio, select_samples, selected_waveform
from .clap_index_store import validate_directory
from .clap_model import get_encoder
from .common import (
    ModelError,
    RetrievalError,
    atomic_write,
    canonical,
    environment,
    file_hash,
    now,
    read_json,
    validate_vectors,
    write_json,
)
from .extension_config import extension_path
from .index_builder import _failure_records, _write_failures
from .metadata import read_small
from .model_snapshots import audio_identity, read_lock


def read_checkpoint(path, tid, source_hash, feature_hash):
    try:
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"].item()))
            vector = z["vector"]
        validate_vectors(vector, (512,))
        if (
            info["backend"] != "clap"
            or info["status"] != "complete"
            or info["track_id"] != tid
            or info["file_sha256"] != source_hash
            or info["audio_feature_config_hash"] != feature_hash
            or not 0 < info["used_duration_sec"] <= 30
        ):
            return None
        return info, vector
    except Exception:
        return None


def _new(root):
    build_id = now().split(".")[0].replace(":", "").replace("-", "") + "_" + uuid.uuid4().hex[:8]
    path = root / f"clap_{build_id}"
    (path / "checkpoints").mkdir(parents=True)
    return build_id, path


def build_index(config, limit=None, resume=None, retry_failed=False, output=None, *, progress=None):
    if retry_failed and not resume:
        raise RetrievalError("CLAP --retry-failed 須搭配 --resume")
    root = Path(output).resolve() if output else extension_path(config, "clap", "index_root")
    protected = [
        config.path(k)
        for k in ("index_root", "audio_root", "model_cache", "evaluation_dir", "query_cache")
    ]
    if any(root == path or root in path.parents or path in root.parents for path in protected):
        raise RetrievalError("CLAP 建庫輸出必須獨立，不能覆蓋 MERT 索引或其他資料目錄")
    root.mkdir(parents=True, exist_ok=True)
    lock = read_lock(config, "clap")
    definition, identity = audio_identity(config, lock)
    if resume:
        name = resume if resume.startswith("clap_") else "clap_" + resume
        if not re.fullmatch(r"clap_[a-zA-Z0-9_-]+", name):
            raise RetrievalError("非法 CLAP build ID")
        directory = root / name
        if not (directory / "build.json").is_file():
            raise RetrievalError(f"找不到 CLAP 續跑工作：{name}")
        job = read_json(directory / "build.json")
        if job.get("backend") != "clap" or job["audio_feature_config_hash"] != identity:
            raise RetrievalError("CLAP 續跑特徵設定／依賴不相容")
        if limit is not None and limit != job["limit"]:
            raise RetrievalError("CLAP 續跑不可改變 limit，全量請建立新工作")
        if (directory / "manifest.json").is_file() and read_json(directory / "manifest.json").get(
            "status"
        ) == "ready":
            parent = directory
            build_id, directory = _new(root)
            shutil.copytree(parent / "checkpoints", directory / "checkpoints", dirs_exist_ok=True)
            shutil.copyfile(parent / "failures.jsonl", directory / "failures.jsonl")
            job = {
                **job,
                "parent_build_id": job["build_id"],
                "build_id": build_id,
                "created_at": now(),
            }
            write_json(directory / "build.json", job)
    else:
        tracks = read_small(config.path("tracks_csv"), limit)
        build_id, directory = _new(root)
        job = {
            "backend": "clap",
            "task": "playlist",
            "schema_version": "1.0",
            "build_id": build_id,
            "created_at": now(),
            "limit": limit,
            "small_expected": tracks.attrs["small_expected"],
            "candidates": tracks.to_dict("records"),
            "audio_feature_definition": definition,
            "audio_feature_config_hash": identity,
            "model_lock": lock,
            "metadata_sha256": file_hash(config.path("tracks_csv")),
        }
        write_json(directory / "build.json", job)
    print(f"CLAP build_id={job['build_id']}；候選={len(job['candidates'])}", flush=True)
    try:
        with FileLock(str(directory / ".build.lock"), timeout=0):
            try:
                return _run(config, root, directory, job, retry_failed, progress)
            except ModelError as e:
                write_json(
                    directory / "last_error.json",
                    {"backend": "clap", "timestamp": now(), "message": str(e)},
                )
                raise
    except Timeout as e:
        raise RetrievalError("另一程序正在建立此 CLAP 索引") from e


def _run(config, root, directory, job, retry_failed, progress):
    failures_path = directory / "failures.jsonl"
    failures = _failure_records(failures_path)
    successful = []
    reused = processed = 0
    for row in tqdm(job["candidates"], desc="CLAP 建庫", unit="首"):
        tid = row["track_id"]
        path = config.path("audio_root") / row["audio_relpath"]
        cp = directory / "checkpoints" / f"{tid:06d}.npz"
        source_hash = None
        cached = None
        try:
            if not path.is_file():
                raise RetrievalError(f"missing_file: {path}")
            source_hash = file_hash(path)
            cached = read_checkpoint(cp, tid, source_hash, job["audio_feature_config_hash"])
            if cached:
                info, vector = cached
                reused += 1
            else:
                if (
                    tid in failures
                    and not retry_failed
                    and failures[tid].get("file_sha256") == source_hash
                ):
                    continue
                audio = load_audio(path, config.audio)
                selection = select_samples(len(audio.waveform))
                waveform = selected_waveform(audio, selection, config.audio)
                encoder = get_encoder(config, job["model_lock"])
                vector = encoder.encode_audio_clip(waveform)
                if file_hash(path) != source_hash:
                    raise RetrievalError("音檔在 CLAP 推論期間變更，請確認來源後重試")
                info = {
                    "backend": "clap",
                    "status": "complete",
                    "track_id": tid,
                    "file_sha256": source_hash,
                    "audio_feature_config_hash": job["audio_feature_config_hash"],
                    "source_duration_sec": audio.source_duration,
                    "used_duration_sec": selection.duration,
                    "start_sample_48k": selection.start,
                    "end_sample_48k": selection.end,
                    "decoder_backend": audio.backend,
                    "device": encoder.device,
                    "cropped": selection.end < len(audio.waveform),
                    "completed_at": now(),
                }
                processed += 1
        except ModelError:
            raise
        except (RetrievalError, FileNotFoundError, PermissionError) as e:
            failures[tid] = {
                "backend": "clap",
                "track_id": tid,
                "file_sha256": source_hash,
                "reason": str(e),
                "timestamp": now(),
            }
            _write_failures(failures_path, failures)
            if progress:
                progress(tid, "failed")
            continue
        if not cached:
            validate_vectors(vector, (512,))
            atomic_write(
                cp, lambda f: np.savez_compressed(f, info=np.array(canonical(info)), vector=vector)
            )
        if tid in failures:
            del failures[tid]
            _write_failures(failures_path, failures)
        successful.append({**row, **info, "row_index": len(successful)})
        if progress:
            progress(tid, "reused" if cached else "completed")
    _write_failures(failures_path, failures)
    if len(successful) + len(failures) != len(job["candidates"]) or not successful:
        raise RetrievalError(
            f"CLAP 未有完整有效結果，不發布索引；可 --resume {job['build_id']} --retry-failed"
        )
    vectors = []
    for row in successful:
        cached = read_checkpoint(
            directory / "checkpoints" / f"{row['track_id']:06d}.npz",
            row["track_id"],
            row["file_sha256"],
            job["audio_feature_config_hash"],
        )
        if cached is None:
            raise RetrievalError("CLAP 發布前發現損壞檢查點，請續跑重算")
        vectors.append(cached[1])
    matrix = np.stack(vectors).astype(np.float32)
    ids = np.asarray([r["track_id"] for r in successful], dtype=np.int64)
    atomic_write(directory / "embeddings.npy", lambda f: np.save(f, matrix, allow_pickle=False))
    atomic_write(directory / "track_ids.npy", lambda f: np.save(f, ids, allow_pickle=False))
    atomic_write(
        directory / "tracks.csv",
        lambda f: f.write(pd.DataFrame(successful).to_csv(index=False).encode("utf-8-sig")),
    )
    files = {
        name: {"sha256": file_hash(directory / name)}
        for name in ("embeddings.npy", "track_ids.npy", "tracks.csv", "failures.jsonl")
    }
    files["embeddings.npy"].update(shape=list(matrix.shape), dtype=str(matrix.dtype))
    files["track_ids.npy"].update(shape=list(ids.shape), dtype=str(ids.dtype))
    manifest = {k: v for k, v in job.items() if k != "candidates"}
    manifest.update(
        status="validating",
        completed_at=now(),
        projection_dim=512,
        candidate_count=len(job["candidates"]),
        success_count=len(successful),
        failure_count=len(failures),
        candidate_track_ids=[r["track_id"] for r in job["candidates"]],
        source_scope="FMA Small all original splits, independent of MERT",
        files=files,
        environment=environment(),
        run_processed_count=processed,
        run_reused_count=reused,
    )
    write_json(directory / "manifest.json", manifest)
    checked = validate_directory(directory, require_ready=False)
    del checked
    manifest["status"] = "ready"
    write_json(directory / "manifest.json", manifest)
    atomic_write(root / "CURRENT", lambda f: f.write((directory.name + "\n").encode("utf-8")))
    return {
        "backend": "clap",
        "build_id": job["build_id"],
        "directory": str(directory),
        "status": "ready",
        "success": len(successful),
        "failed": len(failures),
        "processed": processed,
        "reused": reused,
        "limit": job["limit"],
    }
