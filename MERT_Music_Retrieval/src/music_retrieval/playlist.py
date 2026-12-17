"""Model-free population calibration and deterministic playlist ranking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .common import RetrievalError, validate_vectors


def compute_base_scores(index_vectors, audio_vector, text_vector):
    validate_vectors(np.asarray(audio_vector), (512,))
    validate_vectors(np.asarray(text_vector), (512,))
    if index_vectors.ndim != 2 or index_vectors.shape[1] != 512:
        raise RetrievalError("CLAP 索引必須為 [N,512]，不能使用 MERT 向量")
    audio = np.asarray(index_vectors @ audio_vector, dtype=np.float32)
    text = np.asarray(index_vectors @ text_vector, dtype=np.float32)
    if not np.isfinite(audio).all() or not np.isfinite(text).all():
        raise RetrievalError("CLAP 基礎分數含 NaN／Inf")
    return audio, text


def standardize(scores, epsilon=1e-6):
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (float, int))
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise RetrievalError("z-score 的標準差門檻須為有限正數")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise RetrievalError("校準分數必須為有限一維陣列")
    mean = float(scores.mean()) if len(scores) else 0.0
    std = float(scores.std(ddof=0)) if len(scores) else 0.0
    degenerate = std <= epsilon
    z = np.zeros_like(scores) if degenerate else (scores - mean) / std
    return z, {"mean": mean, "std": std, "ddof": 0, "degenerate": degenerate}


@dataclass
class BaseScores:
    track_ids: np.ndarray
    audio: np.ndarray
    text: np.ndarray
    audio_z: np.ndarray
    text_z: np.ndarray
    calibration: dict


def calibrate(track_ids, audio_scores, text_scores, epsilon=1e-6):
    ids = np.asarray(track_ids, dtype=np.int64)
    audio = np.asarray(audio_scores, dtype=np.float32)
    text = np.asarray(text_scores, dtype=np.float32)
    if (
        ids.ndim != 1
        or ids.shape != audio.shape
        or ids.shape != text.shape
        or len(np.unique(ids)) != len(ids)
    ):
        raise RetrievalError("候選 ID／兩組分數必須一對一且 ID 唯一")
    audio_z, audio_stats = standardize(audio, epsilon)
    text_z, text_stats = standardize(text, epsilon)
    return BaseScores(
        ids,
        audio,
        text,
        audio_z,
        text_z,
        {
            "candidate_count": len(ids),
            "audio": audio_stats,
            "text": text_stats,
            "score_std_epsilon": epsilon,
        },
    )


def fuse(base, text_weight=0.5, playlist_size=10):
    if (
        isinstance(text_weight, bool)
        or not isinstance(text_weight, (float, int))
        or not math.isfinite(text_weight)
        or not 0 <= text_weight <= 1
    ):
        raise RetrievalError("文字影響須介於 0–1")
    if type(playlist_size) is not int or playlist_size <= 0:
        raise RetrievalError("歌單首數必須為正整數")
    scores = (1 - text_weight) * base.audio_z + text_weight * base.text_z
    rows = np.lexsort((base.track_ids, -scores))[:playlist_size]
    return [
        {
            "rank": rank,
            "track_id": int(base.track_ids[i]),
            "audio_score": float(base.audio[i]),
            "text_score": float(base.text[i]),
            "audio_zscore": float(base.audio_z[i]),
            "text_zscore": float(base.text_z[i]),
            "fusion_score": float(scores[i]),
        }
        for rank, i in enumerate(rows, 1)
    ]


def rank_playlist(
    track_ids, audio_scores, text_scores, text_weight=0.5, playlist_size=10, epsilon=1e-6
):
    base = calibrate(track_ids, audio_scores, text_scores, epsilon)
    return {
        "results": fuse(base, text_weight, playlist_size),
        "calibration": base.calibration,
        "fusion_method": "per_query_zscore_v1",
    }
