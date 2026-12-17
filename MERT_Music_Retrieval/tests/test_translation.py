from types import SimpleNamespace

import pytest
import torch

from music_retrieval.common import RetrievalError, write_json
from music_retrieval.translation import (
    TranslationError,
    TranslationService,
    language_of,
    normalize_text,
)


@pytest.mark.parametrize(
    "text,mode,expected",
    [
        ("慢速電子樂", "auto", "zh"),
        ("lo-fi beats", "auto", "en"),
        ("slow 音樂", "auto", "zh"),
        ("English", "zh", "zh"),
        ("中文", "en", "en"),
    ],
)
def test_language_selection(text, mode, expected):
    assert language_of(text, mode) == expected


def test_english_and_manual_override_need_no_translator(config):
    service = TranslationService(config)
    assert (
        service.prepare_english(" soft music, no vocals.\r\n", "auto").effective_english_text
        == "soft music, no vocals."
    )
    assert service.prepare_english("soft music", "en").translation_revision is None
    manual = service.prepare_english("柔和音樂", "auto", "soft music without vocals")
    assert manual.english_source == "manual_override" and manual.translation_revision is None
    assert normalize_text(" cafe\u0301\r\nno vocals! ") == "café\nno vocals!"
    with pytest.raises(RetrievalError):
        service.prepare_english(" \n ")
    with pytest.raises(TranslationError):
        service.prepare_english("中文需要模型")


def translation_double(config, monkeypatch, source_tokens=10, output_tokens=12, fail=False):
    from music_retrieval import translation

    config.data["translation"]["enabled"] = True
    lock = {
        "backend": "translator",
        "model_id": "Helsinki-NLP/opus-mt-zh-en",
        "revision": "d" * 40,
        "tokenizer": {"model_max_length": 512},
        "source_max_positions": 512,
        "generation_config": {},
    }
    write_json(config.path("model_cache") / "translator/model-lock.json", lock)

    class Tokenizer:
        model_max_length = 512

        def __call__(self, *a, **kw):
            assert kw["truncation"] is False
            return {"input_ids": torch.ones((1, source_tokens), dtype=torch.long)}

        def decode(self, *a, **kw):
            return "soft piano music without vocals"

    class Model:
        def generate(self, **kw):
            if fail:
                raise RuntimeError("injected translation failure")
            assert kw["do_sample"] is False and kw["num_beams"] == 4
            result = torch.ones((1, output_tokens + 1), dtype=torch.long)
            result[0, -1] = 0  # forced EOS at the cap is STILL truncation.
            return result

    runtime = SimpleNamespace(
        model=Model(), device="cpu", requested_device="cpu", backend="translator", forward_count=0
    )
    monkeypatch.setattr(translation, "snapshot_path", lambda *a: str(config.source.parent))
    monkeypatch.setattr(translation, "_tokenizer", lambda *a: Tokenizer())
    monkeypatch.setattr(translation, "get_translator", lambda *a: runtime)
    return TranslationService(config), runtime


def test_translation_cache_and_english_bypass(config, monkeypatch):
    service, runtime = translation_double(config, monkeypatch)
    first = service.prepare_english("柔和鋼琴，沒有歌聲")
    second = service.prepare_english("柔和鋼琴，沒有歌聲")
    assert first.effective_english_text == second.effective_english_text
    assert runtime.forward_count == 1 and second.translation_cache_hit
    service.prepare_english("soft music", "en")
    assert runtime.forward_count == 1


@pytest.mark.parametrize("source_tokens,output_tokens", [(513, 4), (10, 128)])
def test_no_source_or_generated_truncation(config, monkeypatch, source_tokens, output_tokens):
    service, runtime = translation_double(config, monkeypatch, source_tokens, output_tokens)
    with pytest.raises(TranslationError, match="上限"):
        service.prepare_english("這個描述不能偷偷截掉")
    assert runtime.forward_count == (0 if source_tokens > 512 else 1)


def test_translation_failure_allows_explicit_manual_english(config, monkeypatch):
    service, runtime = translation_double(config, monkeypatch, fail=True)
    with pytest.raises(TranslationError):
        service.prepare_english("柔和鋼琴")
    result = service.prepare_english("柔和鋼琴", english_override="soft piano")
    assert result.english_source == "manual_override"
    assert result.translated_english is None
    assert result.translation_revision is None
