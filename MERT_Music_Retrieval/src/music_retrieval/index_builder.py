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

from .audio import AudioError, load_audio, select_samples, selected_waveform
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
from .config import feature_identity
from .embedding import extract_all_layers
from .index_store import validate_directory
from .metadata import read_small
from .model import get_runtime, read_model_lock, select_device


def write_checkpoint(path, info, vectors):
    validate_vectors(vectors, (13, 768))
    atomic_write(
        path, lambda f: np.savez_compressed(f, info=np.array(canonical(info)), vectors=vectors)
    )


def read_checkpoint(path, track_id, source_hash, feature_hash):
    try:
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"].item()))
            vectors = z["vectors"]
        validate_vectors(vectors, (13, 768))
        if (
            info["track_id"] != track_id
            or info["file_sha256"] != source_hash
            or info["feature_config_hash"] != feature_hash
            or info["status"] != "complete"
        ):
            return None
        if not 0 < info["used_duration_sec"] <= 30 or info["source_duration_sec"] <= 0:
            return None
        return info, vectors
    except Exception:
        # Unreadable, truncated or incompatible checkpoints are recomputed.
        return None


def _failure_records(path):
    if not path.is_file():
        return {}
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return {int(row["track_id"]): row for row in rows}
    except (ValueError, KeyError, TypeError):
        return {}  # A damaged failure ledger is retried, never trusted as done.


def _write_failures(path, failures):
    content = "".join(canonical(failures[k]) + "\n" for k in sorted(failures))
    atomic_write(path, lambda f: f.write(content.encode("utf-8")))


def _new_directory(root):
    build_id = now().split(".")[0].replace(":", "").replace("-", "") + "_" + uuid.uuid4().hex[:8]
    directory = root / f"index_{build_id}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints").mkdir()
    return build_id, directory


def build_index(config, limit=None, resume=None, retry_failed=False, output=None, *, progress=None):
    if retry_failed and not resume:
        raise RetrievalError("--retry-failed 必須搭配 --resume <build_id>")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise RetrievalError("limit 必須為正整數")
    root = Path(output).resolve() if output else config.path("index_root")
    root.mkdir(parents=True, exist_ok=True)
    lock = read_model_lock(config)
    definition, feature_hash = feature_identity(config, lock)
    if resume:
        name = resume if resume.startswith("index_") else f"index_{resume}"
        if not re.fullmatch(r"index_[a-zA-Z0-9_-]+", name):
            raise RetrievalError("非法 build ID")
        directory = root / name
        if not (directory / "build.json").is_file():
            raise RetrievalError(f"找不到續跑工作：{directory}")
        job = read_json(directory / "build.json")
        if job["feature_config_hash"] != feature_hash:
            raise RetrievalError("續跑特徵設定／數值依賴不相容，請還原環境或開始新建庫工作")
        if limit is not None and limit != job["limit"]:
            raise RetrievalError("續跑不可改變 limit；全量建庫請建立新工作")
        # A ready version can already be memory-mapped by a Windows UI. Always
        # fork it rather than overwrite any published npy or manifest.
        if (directory / "manifest.json").is_file() and read_json(directory / "manifest.json").get(
            "status"
        ) == "ready":
            parent = directory
            build_id, directory = _new_directory(root)
            shutil.copytree(parent / "checkpoints", directory / "checkpoints", dirs_exist_ok=True)
            if (parent / "failures.jsonl").exists():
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
        build_id, directory = _new_directory(root)
        job = {
            "schema_version": "1.0",
            "build_id": build_id,
            "created_at": now(),
            "limit": limit,
            "small_expected": tracks.attrs["small_expected"],
            "candidates": tracks.to_dict("records"),
            "feature_definition": definition,
            "feature_config_hash": feature_hash,
            "model_lock": lock,
            "metadata_sha256": file_hash(config.path("tracks_csv")),
        }
        write_json(directory / "build.json", job)
    print(
        f"build_id={job['build_id']}；候選={len(job['candidates'])}；device={select_device(config.model['device'])}",
        flush=True,
    )
    try:
        with FileLock(str(directory / ".build.lock"), timeout=0):
            try:
                return _run(config, root, directory, job, retry_failed, progress)
            except ModelError as e:
                write_json(
                    directory / "last_error.json",
                    {"kind": "global_model_error", "message": str(e), "timestamp": now()},
                )
                raise
    except Timeout as e:
        raise RetrievalError("另一程序正在建立此版本，請稍後續跑") from e


def _run(config, root, directory, job, retry_failed, progress):
    failures_path = directory / "failures.jsonl"
    failures = _failure_records(failures_path)
    candidates = job["candidates"]
    ids = [row["track_id"] for row in candidates]
    if ids != sorted(set(ids)):
        raise RetrievalError("建庫候選 ID 必須排序且唯一")
    failures = {k: v for k, v in failures.items() if k in set(ids)}
    successes = []
    reused = 0
    processed = 0
    for row in tqdm(candidates, desc="MERT 建庫", unit="首"):
        tid = row["track_id"]
        path = config.path("audio_root") / row["audio_relpath"]
        checkpoint = directory / "checkpoints" / f"{tid:06d}.npz"
        source_hash = None
        cached = None
        try:
            if not path.is_file():
                raise AudioError(f"missing_file: {path}")
            source_hash = file_hash(path)
            cached = read_checkpoint(checkpoint, tid, source_hash, job["feature_config_hash"])
            if cached:
                reused += 1
                info, vectors = cached
            else:
                previous = failures.get(tid)
                if previous and not retry_failed and previous.get("file_sha256") == source_hash:
                    continue
                audio = load_audio(path, config.audio)
                selection = select_samples(len(audio.waveform))
                waveform = selected_waveform(audio, selection, config.audio)
                runtime = get_runtime(config, job["model_lock"])
                vectors = extract_all_layers(waveform, config, runtime)
                if file_hash(path) != source_hash:
                    raise AudioError("音檔於處理期間變更，請確認來源後重試")
                info = {
                    "status": "complete",
                    "track_id": tid,
                    "file_sha256": source_hash,
                    "feature_config_hash": job["feature_config_hash"],
                    "source_duration_sec": audio.source_duration,
                    "used_duration_sec": selection.duration,
                    "start_sample_24k": selection.start,
                    "end_sample_24k": selection.end,
                    "decoder_backend": audio.backend,
                    "device": runtime.device,
                    "cropped": len(audio.waveform) > selection.end,
                    "completed_at": now(),
                }
                processed += 1
        except ModelError:
            raise
        except (AudioError, RetrievalError, FileNotFoundError, PermissionError) as e:
            failures[tid] = {
                "track_id": tid,
                "file_sha256": source_hash,
                "reason": str(e),
                "timestamp": now(),
            }
            _write_failures(failures_path, failures)
            if progress:
                progress(tid, "failed")
            continue
        # Disk errors during checkpoint/ledger writes are GLOBAL, never skipped.
        if not cached:
            write_checkpoint(checkpoint, info, vectors)
        if tid in failures:
            del failures[tid]
            _write_failures(failures_path, failures)
        successes.append(
            {
                **row,
                **{
                    k: info[k]
                    for k in (
                        "file_sha256",
                        "source_duration_sec",
                        "used_duration_sec",
                        "decoder_backend",
                        "device",
                        "cropped",
                    )
                },
            }
        )
        del vectors
        if progress:
            progress(tid, "reused" if cached else "completed")
    _write_failures(failures_path, failures)
    if len(successes) + len(failures) != len(candidates):
        raise RetrievalError("工作未完成：每個候選都必須成功或記錄失敗")
    if not successes:
        raise RetrievalError(
            f"沒有成功歌曲，不發布索引。build_id={job['build_id']}；請檢查 failures.jsonl 並使用 --resume ... --retry-failed"
        )
    # Only final pooled embeddings are combined in memory (~320 MB for 8000).
    vectors = []
    for i, row in enumerate(successes):
        cached = read_checkpoint(
            directory / "checkpoints" / f"{row['track_id']:06d}.npz",
            row["track_id"],
            row["file_sha256"],
            job["feature_config_hash"],
        )
        if cached is None:
            raise RetrievalError("發布前檢查點損壞，請續跑重算")
        vectors.append(cached[1])
        row["row_index"] = i
    embeddings = np.stack(vectors).astype(np.float32)
    track_ids = np.asarray([row["track_id"] for row in successes], dtype=np.int64)
    atomic_write(directory / "embeddings.npy", lambda f: np.save(f, embeddings, allow_pickle=False))
    atomic_write(directory / "track_ids.npy", lambda f: np.save(f, track_ids, allow_pickle=False))
    csv_bytes = pd.DataFrame(successes).to_csv(index=False).encode("utf-8-sig")
    atomic_write(directory / "tracks.csv", lambda f: f.write(csv_bytes))
    files = {
        name: {"sha256": file_hash(directory / name)}
        for name in ("embeddings.npy", "track_ids.npy", "tracks.csv", "failures.jsonl")
    }
    files["embeddings.npy"].update(shape=list(embeddings.shape), dtype=str(embeddings.dtype))
    files["track_ids.npy"].update(shape=list(track_ids.shape), dtype=str(track_ids.dtype))
    manifest = {
        **{
            k: job[k]
            for k in (
                "schema_version",
                "build_id",
                "created_at",
                "limit",
                "small_expected",
                "feature_definition",
                "feature_config_hash",
                "model_lock",
                "metadata_sha256",
            )
        },
        "status": "validating",
        "completed_at": now(),
        "source_scope": "FMA Small, all original splits; track ID ascending",
        "candidate_count": len(candidates),
        "success_count": len(successes),
        "failure_count": len(failures),
        "candidate_track_ids": ids,
        "environment": environment(),
        "runtime_device": select_device(config.model["device"]),
        "files": files,
        "run_reused_count": reused,
        "run_processed_count": processed,
    }
    write_json(directory / "manifest.json", manifest)
    checked = validate_directory(directory, require_ready=False)
    del checked  # Release Windows mmap before any future work; published files are immutable.
    manifest["status"] = "ready"
    write_json(directory / "manifest.json", manifest)
    atomic_write(root / "CURRENT", lambda f: f.write((directory.name + "\n").encode("utf-8")))
    return {
        "build_id": job["build_id"],
        "directory": str(directory),
        "status": "ready",
        "success": len(successes),
        "failed": len(failures),
        "limit": job["limit"],
        "reused": reused,
        "processed": processed,
    }
