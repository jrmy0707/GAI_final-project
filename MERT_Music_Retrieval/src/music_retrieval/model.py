from __future__ import annotations

import os
import re
import time
from pathlib import Path

import numpy as np

from .common import ModelError, environment, now, read_json, write_json
from .model_manager import INFERENCE_LOCK, MODEL_MANAGER


def select_device(requested: str) -> str:
    import torch

    if requested == "cuda" and not torch.cuda.is_available():
        raise ModelError("已指定 CUDA，但目前 PyTorch／NVIDIA 驅動無法使用 CUDA；可改 device: cpu")
    return ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested


def read_model_lock(config):
    if not config.lock_path.is_file():
        raise ModelError("模型尚未準備，請先執行 prepare-model")
    lock = read_json(config.lock_path)
    if lock.get("model_id") != config.model["id"] or not re.fullmatch(
        r"[0-9a-f]{40}", lock.get("revision", "")
    ):
        raise ModelError("model lock 無效，請重新 prepare-model")
    if config.model["revision"] and config.model["revision"] != lock["revision"]:
        raise ModelError("設定與 model lock revision 不一致")
    return lock


def prepare_model(config):
    os.environ.setdefault("HF_MODULES_CACHE", str(config.path("model_cache") / "modules"))
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoFeatureExtractor

    config.path("model_cache").mkdir(parents=True, exist_ok=True)
    revision = config.model["revision"]
    if config.lock_path.exists():
        revision = read_model_lock(config)["revision"]
    if revision is None:
        revision = HfApi().model_info(config.model["id"]).sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ModelError("Hugging Face 未傳回完整 commit SHA")
    path = snapshot_download(
        config.model["id"],
        revision=revision,
        cache_dir=str(config.path("model_cache")),
        allow_patterns=["*.json", "*.py", "*.bin", "*.safetensors", "README.md"],
        max_workers=2,
    )
    processor = AutoFeatureExtractor.from_pretrained(
        path, trust_remote_code=True, local_files_only=True
    )
    if processor.sampling_rate != 24000:
        raise ModelError("官方 processor 取樣率不是 24000")
    lock = {
        "schema_version": "1.0",
        "model_id": config.model["id"],
        "revision": revision,
        "processor": processor.to_dict(),
        "created_at": now(),
    }
    write_json(config.lock_path, lock)
    return lock


class MertRuntime:
    def __init__(self, config, lock):
        os.environ.setdefault("HF_MODULES_CACHE", str(config.path("model_cache") / "modules"))
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoFeatureExtractor, AutoModel

        self.requested_device = select_device(config.model["device"])
        self.device = "cpu"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.lock = lock
        try:
            snapshot = snapshot_download(
                lock["model_id"],
                revision=lock["revision"],
                cache_dir=str(config.path("model_cache")),
                local_files_only=True,
            )
            self.processor = AutoFeatureExtractor.from_pretrained(
                snapshot, revision=lock["revision"], trust_remote_code=True, local_files_only=True
            )
            if self.processor.to_dict() != lock["processor"]:
                raise ModelError("processor 與 model lock 不一致")
            # Load a pinned complete LOCAL snapshot, including its custom code.
            # HF_MODULES_CACHE is placed inside the writable model cache by CLI.
            self.model, self.loading_info = AutoModel.from_pretrained(
                snapshot,
                revision=lock["revision"],
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=torch.float32,
                output_loading_info=True,
            )
            if any(
                self.loading_info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ModelError(f"預訓練權重未完整載入，請使用驗證的依賴版本：{self.loading_info}")
            self.model = self.model.eval()
            MODEL_MANAGER.register("mert", self)
        except Exception as e:
            raise ModelError(f"MERT 載入失敗（不可改用其他模型）：{e}") from e
        kernels = self.model.config.conv_kernel
        strides = self.model.config.conv_stride
        minimum = 1
        for kernel, stride in zip(reversed(kernels), reversed(strides)):
            minimum = (minimum - 1) * stride + kernel
        self.minimum_samples = minimum
        self.forward_count = 0
        self.last_shapes = []
        self.last_requires_grad = None

    def segment_means(self, waveform: np.ndarray) -> np.ndarray:
        import torch

        if len(waveform) < self.minimum_samples:
            raise ModelError(f"輸入小於模型卷積最小長度 {self.minimum_samples} samples")
        with MODEL_MANAGER.use(self), torch.inference_mode():
            try:
                inputs = self.processor(
                    waveform, sampling_rate=24000, return_tensors="pt", padding=False
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
                self.forward_count += 1
                states = outputs.hidden_states
                if len(states) != 13 or any(
                    h.ndim != 3 or h.shape[0] != 1 or h.shape[1] == 0 or h.shape[2] != 768
                    for h in states
                ):
                    raise ModelError("MERT 必須輸出 13 組 [1,T,768] hidden states")
                self.last_shapes = [list(h.shape) for h in states]
                self.last_requires_grad = any(h.requires_grad for h in states)
                pooled = torch.stack([h[0].float().mean(dim=0) for h in states]).cpu().numpy()
                del outputs, states, inputs
                return pooled
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                raise ModelError(
                    "CUDA OOM：已保存完成檢查點，請停止其他 GPU 工作或以 device: cpu 續跑相同 build_id"
                ) from e
            except ModelError:
                raise
            except Exception as e:
                raise ModelError(f"MERT forward 失敗：{e}") from e


_runtime = None
_runtime_key = None


def get_runtime(config, lock=None):
    global _runtime, _runtime_key
    lock = lock or read_model_lock(config)
    key = (str(config.path("model_cache")), lock["revision"], select_device(config.model["device"]))
    with INFERENCE_LOCK:
        if _runtime is not None and _runtime.model is not None and key != _runtime_key:
            raise ModelError("同一程序只允許一個模型實例；更換模型快照或裝置後請重啟程序")
        if _runtime is None or _runtime.model is None:
            _runtime = MertRuntime(config, lock)
            _runtime_key = key
        return _runtime


def smoke_test(config, audio_path=None):
    from .audio import load_audio, select_samples, selected_waveform
    from .embedding import extract_all_layers

    start = time.perf_counter()
    runtime = get_runtime(config)
    if audio_path:
        audio = load_audio(Path(audio_path), config.audio)
        waveform = selected_waveform(audio, select_samples(len(audio.waveform)), config.audio)
        source = str(audio_path)
    else:
        t = np.arange(24000, dtype=np.float32) / 24000
        waveform = (0.1 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 331 * t)).astype(
            np.float32
        )
        source = "synthetic_non_silent_1s (structure test only, not music retrieval)"
    first = extract_all_layers(waveform, config, runtime)
    second = extract_all_layers(waveform, config, runtime)
    if not np.allclose(first, second, atol=2e-5, rtol=2e-5):
        raise ModelError("同設定重複推論不一致，請查明環境差異")
    report = {
        "timestamp": now(),
        "revision": runtime.lock["revision"],
        "source": source,
        "device": runtime.device,
        "shape": list(first.shape),
        "dtype": str(first.dtype),
        "hidden_shapes": runtime.last_shapes,
        "norms": np.linalg.norm(first, axis=1).tolist(),
        "eval": not runtime.model.training,
        "requires_grad": runtime.last_requires_grad,
        "loading_info": runtime.loading_info,
        "minimum_conv_samples": runtime.minimum_samples,
        "repeat_max_abs_diff": float(np.max(np.abs(first - second))),
        "forward_count": runtime.forward_count,
        "seconds": time.perf_counter() - start,
        "environment": environment(),
    }
    if not report["eval"] or report["requires_grad"]:
        raise ModelError("模型未在 eval／inference_mode 運行")
    return report
