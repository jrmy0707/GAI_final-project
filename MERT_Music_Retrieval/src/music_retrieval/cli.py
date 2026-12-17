from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .common import RetrievalError, environment, now, write_json
from .config import load_config


def doctor(config):
    import torch

    from .audio import decoder_identity, ffmpeg_executable
    from .model import select_device

    report = {
        "timestamp": now(),
        "environment": environment(),
        "python_64bit": sys.maxsize > 2**32,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "device": select_device(config.model["device"]),
        "paths": {},
        "issues": [],
    }
    for name, version in report["environment"]["packages"].items():
        if version is None:
            report["issues"].append(f"缺少套件：{name}")
    if sys.version_info[:2] != (3, 11):
        report["issues"].append("初始目標為 Python 3.11；目前使用其他版本")
    if torch.cuda.is_available():
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    try:
        report["ffmpeg"] = {
            "executable": ffmpeg_executable(config.audio.get("ffmpeg_path")),
            **decoder_identity(config.audio.get("ffmpeg_path")),
        }
    except RetrievalError as e:
        report["issues"].append(str(e))
    for key in config.data["paths"]:
        p = config.path(key)
        entry = {"path": str(p), "exists": p.exists()}
        if key not in ("audio_root", "tracks_csv"):
            try:
                p.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=p):
                    pass
                entry["writable"] = True
                entry["exists"] = p.exists()
            except OSError as e:
                entry["writable"] = False
                report["issues"].append(f"無法寫入 {key}: {e}")
        elif not (p.is_file() if key == "tracks_csv" else p.is_dir()):
            report["issues"].append(f"缺少 {key}：{p}")
        report["paths"][key] = entry
    report["model_prepared"] = config.lock_path.is_file()
    return report


def parser():
    root = argparse.ArgumentParser(description="本機 MERT 音樂相似度檢索")
    commands = root.add_subparsers(dest="command", required=True)
    for name in (
        "doctor",
        "prepare-model",
        "smoke-test",
        "prepare-data",
        "build-index",
        "validate-index",
        "serve",
        "query",
        "clear-query-cache",
    ):
        p = commands.add_parser(name)
        p.add_argument("--config", default="config.yaml")
        if name in (
            "doctor",
            "prepare-model",
            "smoke-test",
            "build-index",
            "validate-index",
            "clear-query-cache",
        ):
            p.add_argument(
                "--backend", choices=("mert", "clap", "translator", "all"), default="mert"
            )
        if name in ("doctor", "smoke-test"):
            p.add_argument("--report", type=Path)
        if name == "smoke-test":
            p.add_argument("--audio", type=Path)
        if name in ("prepare-data", "build-index"):
            p.add_argument("--limit", type=int)
        if name == "prepare-data":
            p.add_argument("--check-audio", action="store_true", help="解碼並驗證選段，不呼叫 MERT")
        if name == "build-index":
            p.add_argument("--resume", help="既有 build ID；不重新選擇 limit")
            p.add_argument(
                "--retry-failed", action="store_true", help="搭配 --resume 重試已記錄的單檔失敗"
            )
            p.add_argument("--output", type=Path, help="索引根目錄；包含 CURRENT 與各版本")
        if name in ("query", "validate-index", "serve"):
            p.add_argument("--index", type=Path, help="特定 ready 索引版本目錄，預設讀取 CURRENT")
        if name == "query":
            p.add_argument("--audio", type=Path, required=True)
            p.add_argument("--start", type=float, default=0)
            p.add_argument("--layer", type=int, default=12)
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--exclude-track-ids", type=int, nargs="*", default=[])
    p = commands.add_parser("playlist", help="以參考音樂與文字需求產生 CLAP 歌單")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--text", required=True)
    p.add_argument("--language", choices=("auto", "zh", "en"), default="auto")
    p.add_argument("--english-text")
    p.add_argument("--text-weight", type=float)
    p.add_argument("--size", type=int)
    p.add_argument("--index", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude-track-ids", type=int, nargs="*", default=[])
    return root


def all_backends(config, args):
    from copy import copy

    from .extension_cli import dispatch

    reports, errors = {}, {}
    for backend in ("mert", "clap", "translator"):
        try:
            if backend == "mert":
                if args.command == "doctor":
                    reports[backend] = doctor(config)
                elif args.command == "prepare-model":
                    from .model import prepare_model

                    reports[backend] = prepare_model(config)
                elif args.command == "smoke-test":
                    from .model import smoke_test

                    reports[backend] = smoke_test(config, args.audio)
                elif args.command == "clear-query-cache":
                    from .query import clear_cache

                    reports[backend] = clear_cache(config)
                else:
                    raise RetrievalError("此命令不可使用 --backend all，請選擇 mert 或 clap")
            else:
                specific = copy(args)
                specific.backend = backend
                reports[backend] = dispatch(config, specific)
        except (RetrievalError, OSError, ValueError, ImportError) as e:
            errors[backend] = str(e)
    return {"backends": reports, "errors": errors}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = load_config(args.config)
        # Keep dynamically imported official code inside the project/cache.
        os.environ.setdefault("HF_MODULES_CACHE", str(config.path("model_cache") / "modules"))
        command = args.command
        if command == "playlist":
            from .clap_query import ClapQueryService
            from .playlist_export import export_playlist

            service = ClapQueryService(config, args.index)
            result = service.generate(
                service.upload(args.audio),
                args.start,
                args.text,
                args.language,
                config.data["playlist"]["default_text_weight"]
                if args.text_weight is None
                else args.text_weight,
                config.data["playlist"]["default_size"] if args.size is None else args.size,
                args.english_text,
                args.exclude_track_ids,
            )
            paths = export_playlist(result, args.output)
            result = {
                "effective_english_text": result["effective_english_text"],
                "exported": [str(p) for p in paths],
                "playlist": result,
            }
        elif getattr(args, "backend", "mert") == "all":
            result = all_backends(config, args)
        elif getattr(args, "backend", "mert") != "mert":
            from .extension_cli import dispatch

            result = dispatch(config, args)
        elif command == "doctor":
            result = doctor(config)
        elif command == "prepare-model":
            from .model import prepare_model

            result = prepare_model(config)
        elif command == "smoke-test":
            from .model import smoke_test

            result = smoke_test(config, args.audio)
        elif command == "prepare-data":
            from .metadata import prepare_data

            result = prepare_data(config, args.limit, args.check_audio)
        elif command == "build-index":
            from .index_builder import build_index

            result = build_index(
                config,
                limit=args.limit,
                resume=args.resume,
                retry_failed=args.retry_failed,
                output=args.output,
            )
        elif command == "validate-index":
            from .index_store import load_index

            store = load_index(config, args.index)
            result = {
                "status": "valid",
                "build_id": store.manifest["build_id"],
                "shape": list(store.embeddings.shape),
                "count": len(store.track_ids),
                "limit": store.manifest["limit"],
            }
        elif command == "query":
            from .evaluation import export_result
            from .query import QueryService

            service = QueryService(config, args.index)
            source = service.upload(args.audio)
            result = service.analyze(
                source, args.start, args.layer, exclude_ids=args.exclude_track_ids
            )
            paths = export_result(result, args.output)
            result = {"exported": [str(p) for p in paths], "query": result}
        elif command == "serve":
            from .ui import launch

            launch(config, args.index)
            return 0
        elif command == "clear-query-cache":
            from .query import clear_cache

            result = clear_cache(config)
        if getattr(args, "report", None):
            write_json(args.report, result)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if result.get("errors"):
            return 2
        if command == "doctor":
            issues = result.get("issues", [])
            issues += [
                issue
                for report in result.get("backends", {}).values()
                for issue in report.get("issues", [])
            ]
            return 1 if issues else 0
        return 0
    except KeyboardInterrupt:
        print("工作已中斷；已原子寫入的歌曲檢查點可用 --resume 續跑。", file=sys.stderr)
        return 130
    except (RetrievalError, OSError, ValueError, ImportError) as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
