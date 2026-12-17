from __future__ import annotations

import numpy as np

from .common import ModelError, RetrievalError, validate_vectors
from .model_manager import INFERENCE_LOCK, MODEL_MANAGER
from .model_snapshots import clap_processor, read_lock, snapshot_path


def unit_vector(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (512,) or not np.isfinite(value).all():
        raise RetrievalError("CLAP projected 向量必須為有限值 [512]")
    norm = np.linalg.norm(value)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RetrievalError("CLAP projected 向量範數無效")
    value = np.asarray(value / norm, dtype=np.float32)
    validate_vectors(value, (512,))
    return value


def aggregate_windows(projected, counts):
    if len(projected) != len(counts) or not projected or any(c <= 0 or c > 480000 for c in counts):
        raise RetrievalError("CLAP 視窗或有效長度錯誤")
    vectors = np.stack([unit_vector(v) for v in projected])
    durations = np.asarray(counts, dtype=np.float32) / np.float32(48000)
    average = np.sum(vectors * durations[:, None], axis=0, dtype=np.float32) / durations.sum(
        dtype=np.float32
    )
    return unit_vector(average)


def text_tokens(config, lock, text):
    processor = clap_processor(config, lock)
    inputs = processor.tokenizer(text, return_tensors="pt", truncation=False, padding=False)
    count = int(inputs["input_ids"].shape[1])
    actual = min(
        int(processor.tokenizer.model_max_length),
        int(lock["text_max_positions"]) - int(lock["text_pad_token_id"]) - 1,
    )
    maximum = min(config.data["playlist"]["max_text_tokens"], actual)
    if count > maximum:
        raise RetrievalError(
            f"CLAP 英文描述含 {count} tokens（含 special tokens），上限 {maximum}；請縮短或修改英文"
        )
    return inputs, count, maximum


class ClapEncoder:
    def __init__(self, config, lock):
        import torch
        from transformers import ClapModel

        from .model import select_device

        self.config = config
        self.lock = lock
        self.processor = clap_processor(config, lock)
        self.requested_device = select_device(config.data["clap"]["device"])
        self.device = "cpu"
        self.forward_count = 0
        self.audio_forward_count = 0
        self.text_forward_count = 0
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            self.model, self.loading_info = ClapModel.from_pretrained(
                snapshot_path(config, "clap", lock),
                local_files_only=True,
                torch_dtype=torch.float32,
                output_loading_info=True,
            )
            if any(self.loading_info.values()) or self.model.config.projection_dim != 512:
                raise ModelError(f"CLAP 預訓練權重或 projection 不一致：{self.loading_info}")
            self.model.eval()
            MODEL_MANAGER.register("clap", self)
        except Exception as e:
            raise ModelError(f"CLAP 模型載入失敗：{e}") from e

    @staticmethod
    def projected(output, kind):
        import torch

        value = (
            output if isinstance(output, torch.Tensor) else getattr(output, f"{kind}_embeds", None)
        )
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (1, 512):
            raise ModelError(
                f"CLAP {kind} API 未回傳 projected [1,512] tensor，實際型別 {type(output)}"
            )
        return unit_vector(value[0].float().cpu().numpy())

    def encode_audio_clip(self, waveform_48k):
        import torch

        from .clap_audio import split_windows, validate_waveform

        validate_waveform(waveform_48k, self.config.audio)
        windows = split_windows(waveform_48k)
        vectors = []
        with MODEL_MANAGER.use(self), torch.inference_mode():
            try:
                for window in windows:
                    inputs = self.processor(
                        audios=window,
                        sampling_rate=48000,
                        padding="repeatpad",
                        truncation="rand_trunc",
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    output = self.model.get_audio_features(**inputs)
                    vectors.append(self.projected(output, "audio"))
                    self.forward_count += 1
                    self.audio_forward_count += 1
                    del inputs, output
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                raise ModelError(
                    "CLAP CUDA OOM：保留完成檢查點，請改 clap.device: cpu 後續跑"
                ) from e
            except (ModelError, RetrievalError):
                raise
            except Exception as e:
                raise ModelError(f"CLAP 音訊 forward 失敗：{e}") from e
        return aggregate_windows(vectors, [len(w) for w in windows])

    def encode_english_text(self, text):
        import torch

        inputs, _, _ = text_tokens(self.config, self.lock, text)
        with MODEL_MANAGER.use(self), torch.inference_mode():
            try:
                output = self.model.get_text_features(
                    **{k: v.to(self.device) for k, v in inputs.items()}
                )
                result = self.projected(output, "text")
                self.forward_count += 1
                self.text_forward_count += 1
                return result
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                raise ModelError(
                    "CLAP 文字 CUDA OOM：請改 clap.device: cpu 重試，已完成快取會保留"
                ) from e
            except (ModelError, RetrievalError):
                raise
            except Exception as e:
                raise ModelError(f"CLAP 文字 forward 失敗：{e}") from e


_encoder = None
_encoder_key = None


def get_encoder(config, lock=None):
    global _encoder, _encoder_key
    lock = lock or read_lock(config, "clap")
    key = (str(config.path("model_cache")), lock["revision"], config.data["clap"]["device"])
    with INFERENCE_LOCK:
        if _encoder is not None and _encoder_key != key and _encoder.model is not None:
            raise ModelError("更換 CLAP 快照或裝置後請重啟程序")
        if _encoder is None or _encoder.model is None:
            _encoder = ClapEncoder(config, lock)
            _encoder_key = key
        return _encoder
