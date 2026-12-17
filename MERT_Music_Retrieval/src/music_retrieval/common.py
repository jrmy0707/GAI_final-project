"""Atomic files and reproducible identifiers shared by CLI, UI and indexing."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np


class RetrievalError(RuntimeError):
    """An actionable user or resource error."""


class ModelError(RetrievalError):
    """A global model/shape error: never skip as a bad audio file."""


def now() -> str:
    return datetime.now().astimezone().isoformat()


def canonical(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: Path, writer) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_write(path, lambda f: f.write((canonical(value) + "\n").encode("utf-8")))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


NUMERIC_PACKAGES = (
    "torch",
    "transformers",
    "huggingface-hub",
    "numpy",
    "librosa",
    "soundfile",
    "soxr",
    "scipy",
    "numba",
)


def environment() -> dict:
    packages = {}
    for p in (*NUMERIC_PACKAGES, "pandas", "gradio", "imageio-ffmpeg", "nnAudio", "pytest"):
        try:
            packages[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            packages[p] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def validate_vectors(vectors: np.ndarray, shape=None, normalized=True) -> None:
    if shape is not None and vectors.shape != tuple(shape):
        raise RetrievalError(f"向量形狀錯誤：{vectors.shape}，預期 {shape}")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise RetrievalError("向量必須為有限值 float32")
    norms = np.linalg.norm(vectors, axis=-1)
    if normalized and not np.allclose(norms, 1, atol=2e-5, rtol=2e-5):
        raise RetrievalError("向量 L2 範數不是 1，請重建損壞的特徵")
