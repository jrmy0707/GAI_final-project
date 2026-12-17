from __future__ import annotations

import importlib.metadata
import time

import numpy as np

from .common import RetrievalError, environment, now, validate_vectors
from .extension_config import extension_path
from .model_snapshots import lock_path, prepare_snapshot


def doctor_extension(config, backend):
    from .model import select_device

    section = "translation" if backend == "translator" else "clap"
    report = {
        "backend": backend,
        "enabled": config.data[section]["enabled"],
        "model_prepared": lock_path(config, backend).is_file(),
        "device": select_device(config.data[section]["device"]),
        "issues": [],
        "dependencies": {},
    }
    for package in (
        ("sentencepiece", "sacremoses") if backend == "translator" else ("transformers",)
    ):
        try:
            report["dependencies"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["dependencies"][package] = None
            report["issues"].append(f"缺少 {package}")
    if backend == "clap":
        from .clap_index_store import load_index

        try:
            index = load_index(config)
            report.update(
                index_count=len(index.track_ids), index_build_id=index.manifest["build_id"]
            )
        except RetrievalError as e:
            report["index_status"] = str(e)
    return report


def smoke_clap(config, audio=None):
    from .clap_audio import load_audio, select_samples, selected_waveform, split_windows
    from .clap_model import get_encoder

    started = time.perf_counter()
    encoder = get_encoder(config)
    if audio:
        decoded = load_audio(audio, config.audio)
        waveform = selected_waveform(decoded, select_samples(len(decoded.waveform)), config.audio)
        source = str(audio)
    else:
        t = np.arange(492000, dtype=np.float32) / 48000
        waveform = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        source = "synthetic non-silent 10.25s, structure only"
    before = encoder.forward_count
    first = encoder.encode_audio_clip(waveform)
    second = encoder.encode_audio_clip(waveform)
    text = encoder.encode_english_text("soft electronic instrumental music for relaxing at night")
    validate_vectors(first, (512,))
    validate_vectors(text, (512,))
    if not np.allclose(first, second, atol=2e-5, rtol=2e-5):
        raise RetrievalError("CLAP 重複推論不一致，不能發布索引")
    return {
        "backend": "clap",
        "timestamp": now(),
        "source": source,
        "revision": encoder.lock["revision"],
        "audio_shape": list(first.shape),
        "text_shape": list(text.shape),
        "dtype": str(first.dtype),
        "audio_norm": float(np.linalg.norm(first)),
        "text_norm": float(np.linalg.norm(text)),
        "repeat_max_abs_diff": float(np.abs(first - second).max()),
        "loading_info": encoder.loading_info,
        "windows_samples": [len(x) for x in split_windows(waveform)],
        "device": encoder.device,
        "forward_count": encoder.forward_count - before,
        "seconds": time.perf_counter() - started,
        "environment": environment(),
    }


def smoke_translation(config):
    from .translation import TranslationService

    service = TranslationService(config)
    cases = [
        service.prepare_english(text).to_dict()
        for text in (
            "柔和的電子音色，節奏緩慢，適合夜晚放鬆。",
            "soft ambient music without vocals",
            "慢速 electronic music，no vocals，適合夜晚放鬆。",
        )
    ]
    return {"backend": "translator", "timestamp": now(), "cases": cases}


def dispatch(config, args):
    backend = args.backend
    if backend == "all" and args.command not in (
        "doctor",
        "smoke-test",
        "prepare-model",
        "clear-query-cache",
    ):
        raise RetrievalError("此命令請明確指定 --backend mert 或 clap；translator 不建立音訊索引")
    if args.command == "prepare-model":
        return prepare_snapshot(config, backend)
    if args.command == "doctor":
        return doctor_extension(config, backend)
    if args.command == "smoke-test":
        return smoke_clap(config, args.audio) if backend == "clap" else smoke_translation(config)
    if args.command == "clear-query-cache":
        return clear_extension_cache(config, backend)
    if backend == "translator":
        raise RetrievalError("translator 只負責本機翻譯，不是音訊索引 backend")
    if args.command == "build-index":
        from .clap_index_builder import build_index

        return build_index(config, args.limit, args.resume, args.retry_failed, args.output)
    if args.command == "validate-index":
        from .clap_index_store import load_index

        index = load_index(config, args.index)
        return {
            "status": "valid",
            "backend": "clap",
            "count": len(index.track_ids),
            "shape": list(index.embeddings.shape),
            "build_id": index.manifest["build_id"],
            "limit": index.manifest["limit"],
        }
    raise RetrievalError("不支援的 backend 命令")


def clear_extension_cache(config, backend):
    roots = (
        [extension_path(config, "translation", "cache_dir")]
        if backend == "translator"
        else [
            extension_path(config, "clap", "audio_cache"),
            extension_path(config, "clap", "text_cache"),
        ]
    )
    protected = [
        config.path(k) for k in ("audio_root", "model_cache", "index_root", "evaluation_dir")
    ]
    protected.append(extension_path(config, "clap", "index_root"))
    count = 0
    for root in roots:
        root = root.resolve()
        if any(root == p or root in p.parents or p in root.parents for p in protected):
            raise RetrievalError("擴充快取與原始音檔／模型／索引／評估路徑重疊，拒絕清除")
        if root.is_symlink():
            raise RetrievalError("快取根目錄不能為符號連結")
        # Enumerate only our flat namespace and known generated subdirectories.
        directories = (
            [root]
            if backend == "translator"
            else [root / name for name in ("features", "previews", "candidates")]
        )
        for directory in directories:
            if directory.is_symlink() or (
                directory.exists() and not directory.resolve().is_relative_to(root)
            ):
                raise RetrievalError("快取子目錄已轉向其他位置")
            if directory.is_dir():
                for path in directory.iterdir():
                    if (
                        path.is_file()
                        and not path.is_symlink()
                        and path.suffix
                        in ((".json",) if backend == "translator" else (".npz", ".wav"))
                    ):
                        path.unlink()
                        count += 1
    return {"backend": backend, "cleared_files": count, "scope": [str(p) for p in roots]}
