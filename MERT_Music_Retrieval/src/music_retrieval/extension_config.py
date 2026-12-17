"""Additive settings; none of these fields enter the existing MERT identity."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import RetrievalError

EXTENSION_DEFAULTS = {
    "clap": {
        "enabled": False,
        "model_id": "laion/larger_clap_music",
        "revision": None,
        "device": "auto",
        "dtype": "float32",
        "sample_rate": 48000,
        "max_clip_seconds": 30.0,
        "window_seconds": 10.0,
        "short_padding": "repeatpad",
        "projection_dim": 512,
        "index_root": "data/clap_indexes",
        "audio_cache": "data/query_cache/clap_audio",
        "text_cache": "data/query_cache/clap_text",
        "normalize_each_window": True,
        "window_pooling": "duration_weighted_mean",
    },
    "translation": {
        "enabled": False,
        "model_id": "Helsinki-NLP/opus-mt-zh-en",
        "revision": None,
        "device": "cpu",
        "default_language": "auto",
        "cache_dir": "data/query_cache/translation",
        "do_sample": False,
        "num_beams": 4,
        "max_new_tokens": 128,
    },
    "playlist": {
        "default_size": 10,
        "min_size": 5,
        "max_size": 30,
        "default_text_weight": 0.5,
        "text_weight_step": 0.05,
        "fusion_method": "per_query_zscore_v1",
        "score_std_epsilon": 1e-6,
        "max_text_tokens": 256,
    },
    "runtime": {
        "gpu_residency": "single_audio_model",
        "lazy_load_models": True,
        "inference_concurrency": 1,
    },
}


def extension_path(config, section, key):
    p = Path(config.data[section][key]).expanduser()
    return (config.source.parent / p).resolve() if not p.is_absolute() else p.resolve()


def validate_extension_paths(config):
    if not config.data["clap"]["enabled"] and not config.data["translation"]["enabled"]:
        return
    clap_index = extension_path(config, "clap", "index_root")
    caches = [
        extension_path(config, "clap", "audio_cache"),
        extension_path(config, "clap", "text_cache"),
        extension_path(config, "translation", "cache_dir"),
    ]
    protected = [
        config.path(k) for k in ("audio_root", "model_cache", "index_root", "evaluation_dir")
    ]

    def overlaps(a, b):
        return a == b or a in b.parents or b in a.parents

    if any(overlaps(clap_index, path) for path in protected):
        raise RetrievalError("CLAP 索引路徑須獨立於 MERT 索引、模型、音檔與評估目錄")
    for i, cache in enumerate(caches):
        if any(overlaps(cache, path) for path in [*protected, clap_index, *caches[:i]]):
            raise RetrievalError("CLAP／翻譯快取路徑須各自獨立，不能與音檔、索引、模型或評估重疊")
        mert_cache = config.path("query_cache")
        if cache == mert_cache or cache in mert_cache.parents:
            raise RetrievalError("擴充快取不能覆蓋 MERT query_cache 根目錄")
        if any(
            overlaps(cache, mert_cache / name) for name in ("features", "previews", "candidates")
        ):
            raise RetrievalError("擴充快取不能與 MERT 的特徵或預覽目錄重疊")


def validate_extensions(data):
    for section in ("clap", "translation"):
        values = data[section]
        if type(values["enabled"]) is not bool:
            raise RetrievalError(f"{section}.enabled 必須為布林值")
        rev = values["revision"]
        if rev is not None and (not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev)):
            raise RetrievalError(f"{section}.revision 必須為完整 SHA 或 null")
        allowed = ("auto", "cpu", "cuda") if section == "clap" else ("cpu",)
        if values["device"] not in allowed:
            raise RetrievalError(f"{section}.device 必須為 {allowed}")
        if values["model_id"] != EXTENSION_DEFAULTS[section]["model_id"]:
            raise RetrievalError(f"本擴充固定使用 {EXTENSION_DEFAULTS[section]['model_id']}")
    fixed = {
        "clap": (
            "dtype",
            "sample_rate",
            "max_clip_seconds",
            "window_seconds",
            "short_padding",
            "projection_dim",
            "normalize_each_window",
            "window_pooling",
        ),
        "translation": ("do_sample",),
        "playlist": ("fusion_method",),
        "runtime": tuple(EXTENSION_DEFAULTS["runtime"]),
    }
    for section, keys in fixed.items():
        for key in keys:
            if data[section][key] != EXTENSION_DEFAULTS[section][key]:
                raise RetrievalError(
                    f"固定設定：{section}.{key}={EXTENSION_DEFAULTS[section][key]}"
                )
    p = data["playlist"]
    for section, key, lo, hi in [
        ("playlist", "min_size", 1, 100),
        ("playlist", "max_size", 1, 100),
        ("playlist", "default_size", 1, 100),
        ("playlist", "max_text_tokens", 1, 512),
        ("translation", "num_beams", 1, 16),
        ("translation", "max_new_tokens", 1, 512),
    ]:
        value = data[section][key]
        if type(value) is not int or not lo <= value <= hi:
            raise RetrievalError(f"{section}.{key} 必須為 {lo}–{hi} 的整數")
    if not p["min_size"] <= p["default_size"] <= p["max_size"]:
        raise RetrievalError("歌單預設首數須介於 min_size 與 max_size")
    for key in ("default_text_weight", "text_weight_step", "score_std_epsilon"):
        v = p[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise RetrievalError(f"playlist.{key} 必須為有限數")
    if (
        not 0 <= p["default_text_weight"] <= 1
        or not 0 < p["text_weight_step"] <= 1
        or p["score_std_epsilon"] <= 0
    ):
        raise RetrievalError("文字權重須為 0–1，步進與分布門檻須為正數")
    if data["translation"]["default_language"] not in ("auto", "zh", "en"):
        raise RetrievalError("translation.default_language 必須為 auto/zh/en")
    if data["ui"]["default_tab"] not in ("mert_search", "clap_playlist"):
        raise RetrievalError("ui.default_tab 必須為 mert_search/clap_playlist")
    for section, keys in {
        "clap": ("index_root", "audio_cache", "text_cache"),
        "translation": ("cache_dir",),
    }.items():
        for key in keys:
            if not isinstance(data[section][key], str) or not data[section][key].strip():
                raise RetrievalError(f"{section}.{key} 必須為非空路徑")
