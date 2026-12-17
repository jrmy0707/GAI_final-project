"""Opt-in real pretrained inference. Synthetic audio is explicitly NOT FMA."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml
from conftest import make_metadata

from music_retrieval.audio import (
    ffmpeg_executable,
    select_samples,
    selected_waveform,
    split_segments,
)
from music_retrieval.common import write_json
from music_retrieval.config import Config, load_config
from music_retrieval.index_builder import build_index
from music_retrieval.index_store import load_index
from music_retrieval.model import get_runtime
from music_retrieval.query import QueryService

pytestmark = [
    pytest.mark.mert,
    pytest.mark.skipif(
        os.getenv("MERT_RUN_INTEGRATION") != "1",
        reason="set MERT_RUN_INTEGRATION=1; requires downloaded real MERT",
    ),
]


def test_real_mert_preprocessing_index_query_and_cache(tmp_path):
    project = Path(__file__).resolve().parents[1]
    original = load_config(os.getenv("MERT_TEST_CONFIG", str(project / "config.yaml")))
    data = deepcopy(original.data)
    data["paths"] = {
        key: str(original.path(key)) if key == "model_cache" else str(tmp_path / key)
        for key in data["paths"]
    }
    data["paths"]["tracks_csv"] = str(tmp_path / "tracks.csv")
    config = Config(tmp_path / "integration.yaml", data)
    runtime = get_runtime(config)
    assert not runtime.model.training
    assert not any(runtime.loading_info.values())
    make_metadata(config, ids=(9, 2, 6))
    # Actual stereo 44.1 kHz MP3 files, including a >30s song and a 5.1s
    # song whose <0.25s tail must be merged. All are synthetic structure tests.
    for tid, seconds in ((2, 31.2), (6, 5.1), (9, 0.25)):
        t = np.arange(round(seconds * 44100), dtype=np.float32) / 44100
        left = 0.1 * np.sin(2 * np.pi * (220 + tid) * t)
        right = 0.08 * np.sin(2 * np.pi * (330 + tid) * t)
        wav = tmp_path / f"中文 空白 {tid}.wav"
        sf.write(wav, np.stack([left, right], axis=1), 44100, subtype="PCM_16")
        mp3 = config.path("audio_root") / f"000/{tid:06d}.mp3"
        mp3.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                ffmpeg_executable(),
                "-v",
                "error",
                "-i",
                str(wav),
                "-acodec",
                "libmp3lame",
                "-b:a",
                "128k",
                str(mp3),
            ],
            check=True,
            capture_output=True,
            shell=False,
        )
    count = runtime.forward_count
    result = build_index(config, limit=20)
    store = load_index(config)
    assert result["success"] == 3 and result["failed"] == 0
    assert store.manifest["limit"] == 20 and store.manifest["candidate_count"] == 3
    service = QueryService(config)
    source = service.upload(config.path("audio_root") / "000/000002.mp3")
    selection = select_samples(len(source.audio.waveform))
    assert selection.end == 720000
    assert (
        len(split_segments(selected_waveform(source.audio, selection, config.audio), config.audio))
        == 6
    )
    vectors, hit = service.features(source, selection)
    similarities = np.sum(store.embeddings[0] * vectors, axis=1)
    assert float(similarities.min()) >= 0.9999
    assert not hit
    next_vectors, hit = service.features(source, selection)
    assert hit
    np.testing.assert_array_equal(next_vectors, vectors)
    forwards = runtime.forward_count
    for layer in range(13):
        ranking = service.make_result(source, selection, vectors, layer)
        own = next(row for row in ranking["results"] if row["track_id"] == 2)
        assert own["score"] >= 0.9999
    assert runtime.forward_count == forwards
    preview = service.candidate_preview(2)
    preview_waveform, sr = sf.read(preview, dtype="float32")
    assert sr == 24000 and len(preview_waveform) == 720000
    np.testing.assert_array_equal(
        preview_waveform, selected_waveform(source.audio, selection, config.audio)
    )
    # The installed CLI consumes this ready index and cache while offline.
    config.source.write_text(yaml.safe_dump(config.data), encoding="utf-8")
    cli_output = tmp_path / "CLI 中文.json"
    command = [
        sys.executable,
        "-m",
        "music_retrieval",
        "query",
        "--config",
        str(config.source),
        "--audio",
        str(source.path),
        "--layer",
        "6",
        "--output",
        str(cli_output),
    ]
    checked = subprocess.run(command, capture_output=True, shell=False, timeout=60)
    assert checked.returncode == 0, checked.stderr.decode("utf-8", "replace")
    exported = json.loads(cli_output.read_text(encoding="utf-8"))
    assert exported["layer"] == 6 and exported["feature_cache_hit"]
    assert next(r for r in exported["results"] if r["track_id"] == 2)["score"] >= 0.9999
    assert cli_output.with_suffix(".csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert cli_output.with_name(cli_output.stem + "_ratings.csv").is_file()
    device = runtime.device
    output = project / "logs" / f"integration-{device}"
    np.save(output.with_suffix(".npy"), vectors)
    write_json(
        output.with_suffix(".json"),
        {
            "audio_kind": "synthetic stereo MP3, NOT real music or FMA",
            "synthetic_candidates": 3,
            "actual_fma_candidates": 0,
            "device": device,
            "revision": runtime.lock["revision"],
            "loading_info": runtime.loading_info,
            "min_self_cosine": float(similarities.min()),
            "forward_count": runtime.forward_count - count,
            "layer_switch_extra_forwards": 0,
            "candidate_preview_samples": len(preview_waveform),
            "offline_cli_query_export": "passed",
        },
    )
