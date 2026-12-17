from __future__ import annotations

import importlib.metadata
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache

from .common import ModelError, RetrievalError, digest, now, read_json, write_json
from .extension_config import extension_path
from .model_manager import INFERENCE_LOCK, MODEL_MANAGER
from .model_snapshots import numeric_versions, read_lock, snapshot_path


class TranslationError(RetrievalError):
    pass


def normalize_text(value):
    if not isinstance(value, str):
        raise RetrievalError("文字需求必須為字串")
    return unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n").strip()


def language_of(text, mode="auto"):
    if mode not in ("auto", "zh", "en"):
        raise RetrievalError("語言模式必須為 auto、zh 或 en")
    if mode != "auto":
        return mode
    return (
        "zh"
        if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]", text)
        else "en"
    )


def require_text(text):
    value = normalize_text(text)
    if not value:
        raise RetrievalError("請描述希望的音色、節奏或氛圍，文字需求不能空白")
    return value


@dataclass(frozen=True)
class EnglishPreparation:
    original_text: str
    language_mode: str
    input_language: str
    translated_english: str | None
    effective_english_text: str
    english_source: str
    translation_revision: str | None
    translation_config_hash: str | None
    translation_seconds: float = 0.0
    normalization: str = "NFC_trim_newline_v1"
    translation_cache_hit: bool = False

    def to_dict(self):
        return asdict(self)


@lru_cache(maxsize=4)
def _tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def translation_identity(config, lock):
    params = {
        k: config.data["translation"][k] for k in ("do_sample", "num_beams", "max_new_tokens")
    }
    definition = {
        "version": "marian_translation_v1",
        "revision": lock["revision"],
        "tokenizer": lock["tokenizer"],
        "generation_config": lock["generation_config"],
        "parameters": params,
        "normalization": "NFC_trim_newline_v1",
        "versions": {
            **numeric_versions(),
            **{p: importlib.metadata.version(p) for p in ("sentencepiece", "sacremoses")},
        },
    }
    return definition, digest(definition)


class TranslatorRuntime:
    def __init__(self, config, lock):
        import torch
        from transformers import AutoModelForSeq2SeqLM

        self.requested_device = self.device = "cpu"
        self.forward_count = 0
        self.config = config
        self.lock = lock
        try:
            self.model, self.loading_info = AutoModelForSeq2SeqLM.from_pretrained(
                snapshot_path(config, "translator", lock),
                local_files_only=True,
                torch_dtype=torch.float32,
                output_loading_info=True,
            )
            if any(self.loading_info.values()):
                raise ModelError(f"翻譯預訓練權重未完整載入：{self.loading_info}")
            self.model.eval()
            MODEL_MANAGER.register("translator", self)
        except Exception as e:
            raise TranslationError(f"本機翻譯模型載入失敗，請檢查模型或手動填入英文：{e}") from e


_runtime = None
_runtime_key = None


def get_translator(config, lock):
    global _runtime, _runtime_key
    key = (str(config.path("model_cache")), lock["revision"])
    with INFERENCE_LOCK:
        if _runtime is not None and _runtime_key != key and _runtime.model is not None:
            raise TranslationError("更換翻譯模型快照後請重啟程序")
        if _runtime is None or _runtime.model is None:
            _runtime = TranslatorRuntime(config, lock)
            _runtime_key = key
        return _runtime


class TranslationService:
    def __init__(self, config):
        self.config = config

    def prepare_english(self, original_text, language="auto", english_override=None):
        original = require_text(original_text)
        detected = language_of(original, language)
        if english_override is not None:
            return EnglishPreparation(
                original,
                language,
                detected,
                None,
                require_text(english_override),
                "manual_override",
                None,
                None,
            )
        if detected == "en":
            return EnglishPreparation(
                original, language, detected, None, original, "original_english", None, None
            )
        if not self.config.data["translation"]["enabled"]:
            raise TranslationError("中文翻譯尚未啟用；可輸入英文，或自行填寫並採用有效英文描述")
        try:
            lock = read_lock(self.config, "translator")
            definition, identity = translation_identity(self.config, lock)
        except (ModelError, OSError, ValueError) as e:
            raise TranslationError(f"中文翻譯未就緒：{e}；可手動填入英文後繼續") from e
        key = digest(
            {
                "original": original,
                "mode": language,
                "detected": detected,
                "translation_hash": identity,
            }
        )
        path = extension_path(self.config, "translation", "cache_dir") / f"{key}.json"
        with INFERENCE_LOCK:
            if path.is_file():
                try:
                    stored = read_json(path)
                    if stored["key"] == key:
                        return EnglishPreparation(
                            **{
                                **stored["preparation"],
                                "translation_seconds": 0.0,
                                "translation_cache_hit": True,
                            }
                        )
                except (KeyError, ValueError, TypeError, OSError):
                    pass
            started = time.perf_counter()
            import torch

            tokenizer = _tokenizer(snapshot_path(self.config, "translator", lock))
            inputs = tokenizer(original, return_tensors="pt", truncation=False, padding=False)
            count = int(inputs["input_ids"].shape[1])
            maximum = min(int(tokenizer.model_max_length), int(lock["source_max_positions"]))
            if count > maximum:
                raise TranslationError(
                    f"中文來源含 {count} tokens，上限 {maximum}；請縮短原文或手動提供英文，不會自動截斷"
                )
            runtime = get_translator(self.config, lock)
            params = definition["parameters"]
            try:
                with MODEL_MANAGER.use(runtime), torch.inference_mode():
                    output = runtime.model.generate(**inputs, **params)
                    runtime.forward_count += 1
                generated = int(output.shape[1]) - 1
                if generated >= params["max_new_tokens"]:
                    raise TranslationError(
                        f"翻譯已達輸出上限 {params['max_new_tokens']} tokens；請縮短原文或檢查並手動提供英文"
                    )
                translated = require_text(tokenizer.decode(output[0], skip_special_tokens=True))
            except TranslationError:
                raise
            except Exception as e:
                raise TranslationError(
                    f"本機翻譯失敗：{e}；可明確採用手動英文，不會以中文繼續檢索"
                ) from e
            prep = EnglishPreparation(
                original,
                language,
                detected,
                translated,
                translated,
                "translation",
                lock["revision"],
                identity,
                time.perf_counter() - started,
            )
            write_json(
                path,
                {
                    "key": key,
                    "timestamp": now(),
                    "preparation": prep.to_dict(),
                    "source_token_count": count,
                    "generated_token_count": generated,
                },
            )
            return prep
