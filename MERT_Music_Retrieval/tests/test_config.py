from copy import deepcopy
from unittest.mock import patch

import pytest
import yaml

from music_retrieval.common import RetrievalError
from music_retrieval.config import feature_identity, load_config
from music_retrieval.model import read_model_lock, select_device


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model", "revision", "main"),
        ("model", "device", "gpu"),
        ("audio", "sample_rate", 16000),
        ("retrieval", "default_layer", True),
        ("audio", "min_segment_seconds", -1),
        ("ui", "share", True),
    ],
)
def test_invalid_config(config, section, key, value):
    data = deepcopy(config.data)
    data[section][key] = value
    config.source.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(RetrievalError):
        load_config(config.source)


def test_paths_relative_to_config_and_device_not_feature(config, monkeypatch):
    from music_retrieval import config as module

    assert config.path("audio_root").is_relative_to(config.source.parent)
    lock = read_model_lock(config)
    first = feature_identity(config, lock)[1]
    config.model["device"] = "cpu"
    config.data["retrieval"]["default_layer"] = 0
    assert feature_identity(config, lock)[1] == first
    original = module.environment

    def wheel_environment():
        value = original()
        value["packages"]["torch"] = value["packages"]["torch"].split("+")[0] + "+cpu"
        return value

    monkeypatch.setattr(module, "environment", wheel_environment)
    assert feature_identity(config, lock)[1] == first


def test_explicit_unavailable_cuda_errors():
    with patch("torch.cuda.is_available", return_value=False):
        assert select_device("auto") == "cpu"
        with pytest.raises(RetrievalError):
            select_device("cuda")
