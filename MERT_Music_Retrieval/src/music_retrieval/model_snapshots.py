from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from .common import ModelError, digest, file_hash, now, read_json, write_json


def section_for(backend):
    return "translation" if backend == "translator" else "clap"


def cache_root(config, backend):
    return config.path("model_cache") / backend


def lock_path(config, backend):
    return cache_root(config, backend) / "model-lock.json"


def read_lock(config, backend):
    path = lock_path(config, backend)
    if not path.is_file():
        raise ModelError(f"{backend} 模型尚未準備，請執行 prepare-model --backend {backend}")
    lock = read_json(path)
    cfg = config.data[section_for(backend)]
    if (
        lock.get("backend") != backend
        or lock.get("model_id") != cfg["model_id"]
        or not re.fullmatch(r"[0-9a-f]{40}", lock.get("revision", ""))
    ):
        raise ModelError(f"{backend} model lock 無效")
    if cfg["revision"] and cfg["revision"] != lock["revision"]:
        raise ModelError(f"{backend} 設定與 model lock revision 不一致")
    return lock


def snapshot_path(config, backend, lock):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            lock["model_id"],
            revision=lock["revision"],
            cache_dir=str(cache_root(config, backend)),
            local_files_only=True,
        )
    except Exception as e:
        raise ModelError(
            f"{backend} 固定快照不完整，請 prepare-model --backend {backend}：{e}"
        ) from e


def tokenizer_summary(tokenizer, path):
    files = {
        p.name: file_hash(p)
        for p in Path(path).iterdir()
        if p.is_file()
        and (
            p.suffix in (".spm", ".model", ".txt")
            or p.name
            in ("vocab.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
        )
    }
    return {
        "class": tokenizer.__class__.__name__,
        "model_max_length": tokenizer.model_max_length,
        "special_tokens": tokenizer.special_tokens_map,
        "files": files,
    }


def prepare_snapshot(config, backend):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoTokenizer, ClapProcessor, GenerationConfig

    cfg = config.data[section_for(backend)]
    old = read_lock(config, backend) if lock_path(config, backend).is_file() else None
    if old:
        try:
            local = Path(snapshot_path(config, backend, old))
            required = [old.get("weight_file", "pytorch_model.bin"), "config.json"]
            required += list(old.get("tokenizer", {}).get("files", {}))
            if backend == "clap":
                required.append("preprocessor_config.json")
            if all((local / name).is_file() for name in required):
                return old
        except ModelError:
            pass
    revision = old["revision"] if old else cfg["revision"]
    info = HfApi().model_info(cfg["model_id"], revision=revision)
    revision = info.sha
    names = [item.rfilename for item in info.siblings]
    weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
    if os.getenv("MERT_HF_RANGE_DOWNLOAD") == "1":
        from .model_download import download_pinned_weight

        download_pinned_weight(cfg["model_id"], revision, weight, cache_root(config, backend))
    path = snapshot_download(
        cfg["model_id"],
        revision=revision,
        cache_dir=str(cache_root(config, backend)),
        max_workers=2,
        allow_patterns=[weight, "*.json", "*.txt", "*.spm", "*.model"],
    )
    model_config = AutoConfig.from_pretrained(path, local_files_only=True)
    lock = {
        "schema_version": "1.0",
        "backend": backend,
        "model_id": cfg["model_id"],
        "revision": revision,
        "created_at": now(),
        "weight_file": weight,
    }
    if backend == "clap":
        processor = ClapProcessor.from_pretrained(path, local_files_only=True)
        if model_config.projection_dim != 512 or processor.feature_extractor.sampling_rate != 48000:
            raise ModelError("指定 CLAP 必須為 48 kHz、512 維 projected 空間")
        lock.update(
            processor=processor.feature_extractor.to_dict(),
            tokenizer=tokenizer_summary(processor.tokenizer, path),
            projection_dim=512,
            text_max_positions=model_config.text_config.max_position_embeddings,
            text_pad_token_id=model_config.text_config.pad_token_id,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        generation = (
            GenerationConfig.from_pretrained(path, local_files_only=True)
            if (Path(path) / "generation_config.json").exists()
            else GenerationConfig.from_model_config(model_config)
        )
        lock.update(
            tokenizer=tokenizer_summary(tokenizer, path),
            source_max_positions=model_config.max_position_embeddings,
            generation_config=generation.to_dict(),
        )
    write_json(lock_path(config, backend), lock)
    return lock


@lru_cache(maxsize=4)
def _clap_processor(path):
    from transformers import ClapProcessor

    return ClapProcessor.from_pretrained(path, local_files_only=True)


def clap_processor(config, lock):
    path = snapshot_path(config, "clap", lock)
    processor = _clap_processor(path)
    if processor.feature_extractor.to_dict() != lock["processor"]:
        raise ModelError("CLAP processor 與索引快照不同")
    if _tokenizer_files(path, tuple(sorted(lock["tokenizer"].get("files", {})))) != lock[
        "tokenizer"
    ].get("files", {}):
        raise ModelError("CLAP tokenizer 檔案與索引快照不同")
    return processor


@lru_cache(maxsize=4)
def _tokenizer_files(path, names):
    return {name: file_hash(Path(path) / name) for name in names}


def numeric_versions():
    from .common import NUMERIC_PACKAGES, environment

    packages = environment()["packages"]
    return {
        k: (packages[k].split("+")[0] if k == "torch" and packages[k] else packages[k])
        for k in NUMERIC_PACKAGES
    }


def audio_identity(config, lock):
    from .audio import decoder_identity

    definition = {
        "backend": "clap",
        "version": "clap_audio_v1",
        "model_id": lock["model_id"],
        "revision": lock["revision"],
        "processor": lock["processor"],
        "projection_dim": 512,
        "sample_rate": 48000,
        "max_clip_seconds": 30.0,
        "window_samples": 480000,
        "padding": "repeatpad",
        "truncation": "rand_trunc",
        "batch_size": 1,
        "rng_policy": "no_random_path_for_windows_at_most_10s",
        "mono_policy": "mean_channels",
        "resample": {
            "backend": "librosa",
            "type": config.audio["resample_type"],
            "fix": False,
            "scale": False,
        },
        "min_segment_seconds": config.audio["min_segment_seconds"],
        "silence_rms_threshold": config.audio["silence_rms_threshold"],
        "pooling": "l2_each_window_duration_weighted_mean_then_l2",
        "min_l2_norm": 1e-12,
        "dtype": "float32",
        "tf32": False,
        "numeric_versions": numeric_versions(),
        "decoder": decoder_identity(config.audio.get("ffmpeg_path")),
    }
    return definition, digest(definition)


def text_identity(config, lock):
    definition = {
        "backend": "clap",
        "version": "clap_text_v1",
        "model_id": lock["model_id"],
        "revision": lock["revision"],
        "tokenizer": lock["tokenizer"],
        "projection_dim": 512,
        "max_text_tokens": config.data["playlist"]["max_text_tokens"],
        "normalization": "NFC_trim_newline_v1",
        "pooling": "official_text_projection_then_l2",
        "dtype": "float32",
        "tf32": False,
        "numeric_versions": numeric_versions(),
    }
    return definition, digest(definition)
