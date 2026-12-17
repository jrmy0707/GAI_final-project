from __future__ import annotations

import csv
import io
from pathlib import Path

from .common import RetrievalError, atomic_write, write_json

ROOT_FIELDS = [
    "schema_version",
    "backend",
    "task",
    "query_id",
    "source_name",
    "source_sha256",
    "start_sample_48k",
    "end_sample_48k",
    "sample_rate",
    "used_duration_sec",
    "original_text",
    "language_mode",
    "input_language",
    "translated_english",
    "effective_english_text",
    "english_source",
    "clap_revision",
    "translation_revision",
    "audio_feature_config_hash",
    "text_feature_config_hash",
    "index_build_id",
    "fusion_method",
    "text_weight",
    "playlist_size_requested",
    "playlist_size_returned",
    "timestamp",
]
TRACK_FIELDS = [
    "rank",
    "track_id",
    "title",
    "artist",
    "genre_top",
    "audio_score",
    "text_score",
    "audio_zscore",
    "text_zscore",
    "fusion_score",
    "audio_relpath",
    "file_sha256",
    "candidate_start_sample_48k",
    "candidate_end_sample_48k",
]
RATING_FIELDS = [
    "music_similarity_1_to_5",
    "text_match_1_to_5",
    "playlist_acceptance_1_to_5",
    "comments",
]
TIMING_FIELDS = [
    "translation",
    "audio_features",
    "text_features",
    "base_scores",
    "analysis_total",
    "ranking",
]


def export_playlist(result, output):
    if (
        result.get("backend") != "clap"
        or result.get("task") != "playlist"
        or any(k not in result for k in ROOT_FIELDS)
    ):
        raise RetrievalError("只能匯出完整且有效的 CLAP 歌單快照")
    output = Path(output).resolve().with_suffix(".json")
    paths = [output, output.with_suffix(".csv"), output.with_name(output.stem + "_ratings.csv")]
    write_json(paths[0], result)
    fields = (
        ROOT_FIELDS
        + TRACK_FIELDS
        + [
            "audio_mean",
            "audio_std",
            "audio_degenerate",
            "text_mean",
            "text_std",
            "text_degenerate",
        ]
        + [f"seconds_{key}" for key in TIMING_FIELDS]
    )
    rows = []
    for track in result["results"]:
        row = {**{k: result[k] for k in ROOT_FIELDS}, **{k: track[k] for k in TRACK_FIELDS}}
        for kind in ("audio", "text"):
            for key in ("mean", "std", "degenerate"):
                row[f"{kind}_{key}"] = result["calibration"][kind][key]
        for key in TIMING_FIELDS:
            row[f"seconds_{key}"] = result["timings_seconds"][key]
        rows.append(row)
    for path, columns in ((paths[1], fields), (paths[2], fields + RATING_FIELDS)):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            [{**row, **{key: "" for key in columns if key in RATING_FIELDS}} for row in rows]
        )
        atomic_write(path, lambda f: f.write(stream.getvalue().encode("utf-8-sig")))
    return paths
