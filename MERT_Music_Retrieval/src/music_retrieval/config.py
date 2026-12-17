from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import yaml

from .common import NUMERIC_PACKAGES, RetrievalError, digest, environment
from .extension_config import EXTENSION_DEFAULTS, validate_extension_paths, validate_extensions

DEFAULTS = {
    "project": {"schema_version": "1.0"},
    "paths": {
        "audio_root": "data/raw/fma_small",
        "tracks_csv": "data/raw/fma_metadata/tracks.csv",
        "index_root": "data/indexes",
        "model_cache": "data/model_cache",
        "query_cache": "data/query_cache",
        "evaluation_dir": "data/evaluations",
    },
    "model": {
        "id": "m-a-p/MERT-v1-95M",
        "revision": None,
        "device": "auto",
        "dtype": "float32",
        "layers": list(range(13)),
    },
    "audio": {
        "sample_rate": 24000,
        "max_clip_seconds": 30.0,
        "chunk_seconds": 5.0,
        "min_segment_seconds": 0.25,
        "short_tail_policy": "merge_previous",
        "mono_policy": "mean_channels",
        "resample_type": "soxr_hq",
        "silence_rms_threshold": 1e-6,
        "ffmpeg_path": None,
    },
    "embedding": {
        "forward_batch_size": 1,
        "temporal_pooling": "mean",
        "chunk_pooling": "duration_weighted_mean",
        "normalization": "l2_after_aggregation",
        "min_l2_norm": 1e-12,
    },
    "retrieval": {"top_k": 5, "default_layer": 12},
    "ui": {"host": "127.0.0.1", "port": 7860, "share": False, "default_tab": "mert_search"},
    **deepcopy(EXTENSION_DEFAULTS),
}


@dataclass
class Config:
    source: Path
    data: dict

    def path(self, key: str) -> Path:
        p = Path(self.data["paths"][key]).expanduser()
        return (self.source.parent / p).resolve() if not p.is_absolute() else p.resolve()

    @property
    def lock_path(self):
        return self.path("model_cache") / "model-lock.json"

    @property
    def audio(self):
        return self.data["audio"]

    @property
    def model(self):
        return self.data["model"]


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    if not path.is_file():
        raise RetrievalError(f"設定檔不存在：{path}；請先複製 config.example.yaml 為 config.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RetrievalError("YAML 頂層必須為 mapping")
    data = deepcopy(DEFAULTS)
    for section, values in raw.items():
        if section not in data or not isinstance(values, dict) or set(values) - set(data[section]):
            raise RetrievalError(f"未知設定或設定型別錯誤：{section}")
        data[section].update(values)
    for section, keys in {
        "model": ["id", "dtype", "layers"],
        "audio": [
            "sample_rate",
            "max_clip_seconds",
            "chunk_seconds",
            "short_tail_policy",
            "mono_policy",
            "resample_type",
        ],
        "embedding": list(DEFAULTS["embedding"]),
    }.items():
        for key in keys:
            if key == "min_l2_norm":
                continue
            if data[section][key] != DEFAULTS[section][key] or type(data[section][key]) is not type(
                DEFAULTS[section][key]
            ):
                raise RetrievalError(f"基礎版固定 {section}.{key}={DEFAULTS[section][key]}")
    if str(data["project"]["schema_version"]) != "1.0":
        raise RetrievalError("不支援的設定 schema")
    if data["model"]["device"] not in ("auto", "cpu", "cuda"):
        raise RetrievalError("device 必須為 auto/cpu/cuda")
    rev = data["model"]["revision"]
    if rev is not None and (not isinstance(rev, str) or not re.fullmatch(r"[a-f0-9]{40}", rev)):
        raise RetrievalError("revision 必須是完整 commit SHA 或 null")
    for section, key in [
        ("audio", "min_segment_seconds"),
        ("audio", "silence_rms_threshold"),
        ("embedding", "min_l2_norm"),
    ]:
        value = data[section][key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise RetrievalError(f"{section}.{key} 必須為有限正數")
    if data["audio"]["min_segment_seconds"] > 5:
        raise RetrievalError("min_segment_seconds 不能超過 chunk_seconds")
    for key in data["paths"]:
        if not isinstance(data["paths"][key], str) or not data["paths"][key].strip():
            raise RetrievalError(f"paths.{key} 必須為非空路徑")
    ff = data["audio"]["ffmpeg_path"]
    if ff is not None:
        if not isinstance(ff, str) or not ff:
            raise RetrievalError("ffmpeg_path 必須為路徑或 null")
        data["audio"]["ffmpeg_path"] = str((path.parent / Path(ff)).resolve())
    for section, key, low, high in [
        ("retrieval", "top_k", 1, 5),
        ("retrieval", "default_layer", 0, 12),
        ("ui", "port", 1, 65535),
    ]:
        v = data[section][key]
        if type(v) is not int or not low <= v <= high:
            raise RetrievalError(f"{section}.{key} 必須為 {low}–{high} 的整數")
    if data["ui"]["share"] is not False or data["ui"]["host"] != "127.0.0.1":
        raise RetrievalError("本機版固定 host=127.0.0.1、share=false")
    validate_extensions(data)
    config = Config(path, data)
    validate_extension_paths(config)
    return config


def feature_definition(config: Config, lock: dict) -> dict:
    from .audio import decoder_identity

    env = environment()["packages"]
    versions = {
        p: (env[p].split("+")[0] if p == "torch" and env[p] else env[p]) for p in NUMERIC_PACKAGES
    }
    audio = {k: v for k, v in config.audio.items() if k != "ffmpeg_path"}
    return {
        "pipeline_version": "1.0.0",
        "model_id": lock["model_id"],
        "revision": lock["revision"],
        "processor": lock["processor"],
        "audio": audio,
        "resample_kwargs": {"fix": False, "scale": False},
        "embedding": config.data["embedding"],
        "layers": list(range(13)),
        "dtype": "float32",
        "tf32": False,
        "numeric_versions": versions,
        "decoder": decoder_identity(config.audio.get("ffmpeg_path")),
    }


def feature_identity(config: Config, lock: dict) -> tuple[dict, str]:
    definition = feature_definition(config, lock)
    return definition, digest(definition)
