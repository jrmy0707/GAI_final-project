from __future__ import annotations

import numpy as np

from .audio import split_segments, validate_waveform
from .common import RetrievalError, validate_vectors
from .model import INFERENCE_LOCK, get_runtime


def aggregate(segment_means, sample_counts, min_norm=1e-12):
    means = np.asarray(segment_means, dtype=np.float32)
    counts = np.asarray(sample_counts, dtype=np.float32)
    if (
        means.ndim != 3
        or means.shape[1:] != (13, 768)
        or len(means) != len(counts)
        or np.any(counts <= 0)
    ):
        raise RetrievalError("片段向量或有效樣本長度無效")
    durations = counts / np.float32(24000)
    embedding = np.sum(means * durations[:, None, None], axis=0, dtype=np.float32) / durations.sum(
        dtype=np.float32
    )
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    if (
        not np.isfinite(embedding).all()
        or not np.isfinite(norms).all()
        or np.any(norms <= min_norm)
    ):
        raise RetrievalError("任一層出現 NaN／Inf 或零範數，整首特徵已拒絕")
    result = np.asarray(embedding / norms, dtype=np.float32)
    validate_vectors(result, (13, 768))
    return result


def extract_all_layers(waveform_24k: np.ndarray, config, runtime=None) -> np.ndarray:
    validate_waveform(waveform_24k, config.audio)
    runtime = runtime or get_runtime(config)
    segments = split_segments(waveform_24k, config.audio)
    # Only pooled [13,768] values persist between forwards; no per-frame history.
    with INFERENCE_LOCK:
        means = [runtime.segment_means(segment) for segment in segments]
    return aggregate(means, [len(s) for s in segments], config.data["embedding"]["min_l2_norm"])
