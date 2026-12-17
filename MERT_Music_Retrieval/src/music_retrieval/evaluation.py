from __future__ import annotations

import csv
import io
from pathlib import Path

from .common import RetrievalError, atomic_write, write_json

RATING_FIELDS = ["overall_similarity_1_to_5", "timbre_notes", "rhythm_mood_notes", "comments"]
QUERY_FIELDS = [
    "query_id",
    "source_name",
    "source_sha256",
    "start_sample_24k",
    "end_sample_24k",
    "sample_rate",
    "used_duration_sec",
    "layer",
    "feature_config_hash",
    "index_build_id",
    "timestamp",
    "processing_seconds",
    "search_seconds",
]
RESULT_FIELDS = ["rank", "track_id", "score", "title", "artist", "genre_top"]


def _csv(path, rows, fields):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda output: output.write(f.getvalue().encode("utf-8-sig")))


def export_result(result: dict, output: Path):
    required = set(QUERY_FIELDS) | {"schema_version", "results"}
    if not required.issubset(result):
        raise RetrievalError("匯出結果缺少必要欄位")
    output = Path(output).resolve().with_suffix(".json")
    flat = [{**{k: result[k] for k in QUERY_FIELDS}, **row} for row in result["results"]]
    paths = [output, output.with_suffix(".csv"), output.with_name(output.stem + "_ratings.csv")]
    write_json(paths[0], result)
    _csv(paths[1], flat, QUERY_FIELDS + RESULT_FIELDS)
    _csv(
        paths[2],
        [{**row, **{field: "" for field in RATING_FIELDS}} for row in flat],
        QUERY_FIELDS + RESULT_FIELDS + RATING_FIELDS,
    )
    return paths
