from __future__ import annotations

from pathlib import Path

import pandas as pd

from .audio import AudioError, load_audio, select_samples, selected_waveform
from .common import RetrievalError, now


def audio_relpath(track_id: int) -> str:
    name = f"{track_id:06d}"
    return f"{name[:3]}/{name}.mp3"


def read_small(tracks_csv: Path, limit: int | None = None) -> pd.DataFrame:
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise RetrievalError("limit 必須為正整數")
    if not Path(tracks_csv).is_file():
        raise RetrievalError(
            f"找不到 FMA tracks.csv：{tracks_csv}；請依 docs/setup_windows.md 放置官方資料"
        )
    try:
        raw = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    except (ValueError, pd.errors.ParserError) as e:
        raise RetrievalError(f"metadata 解析失敗：{e}") from e
    if raw.index.has_duplicates:
        raise RetrievalError("metadata 含重複 track ID，不能猜測對應")
    if ("set", "subset") not in raw.columns or raw[("set", "subset")].isna().any():
        raise RetrievalError("metadata 缺少 Small 歸屬資訊 ('set','subset')")
    try:
        ids = pd.to_numeric(raw.index, errors="raise")
        if any(int(i) != i or i < 0 for i in ids):
            raise ValueError("ID 必須為非負整數")
        raw.index = ids.astype("int64")
    except (ValueError, TypeError, OverflowError) as e:
        raise RetrievalError(f"非法 track ID：{e}") from e
    if raw.index.has_duplicates:
        raise RetrievalError("數值化後的 metadata track ID 重複")
    small = raw.loc[raw[("set", "subset")] == "small"].sort_index()
    if small.empty:
        raise RetrievalError("metadata 中沒有 Small 歌曲")
    expected = len(small)
    if limit is not None:
        small = small.iloc[:limit]

    def display(row, col, fallback):
        value = row.get(col, None)
        return fallback if value is None or pd.isna(value) or not str(value).strip() else str(value)

    rows = [
        {
            "track_id": int(tid),
            "title": display(row, ("track", "title"), f"Track {tid}"),
            "artist": display(row, ("artist", "name"), "未知歌手"),
            "genre_top": display(row, ("track", "genre_top"), ""),
            "audio_relpath": audio_relpath(int(tid)),
        }
        for tid, row in small.iterrows()
    ]
    result = pd.DataFrame(rows)
    result.attrs["small_expected"] = expected
    return result


def prepare_data(config, limit=None, check_audio=False):
    tracks = read_small(config.path("tracks_csv"), limit)
    found = 0
    success = 0
    failures = []
    for row in tracks.to_dict("records"):
        path = config.path("audio_root") / row["audio_relpath"]
        if not path.is_file():
            failures.append(
                {"track_id": row["track_id"], "reason": "missing_file", "path": str(path)}
            )
            continue
        found += 1
        if check_audio:
            try:
                audio = load_audio(path, config.audio)
                selected_waveform(audio, select_samples(len(audio.waveform)), config.audio)
            except AudioError as e:
                failures.append({"track_id": row["track_id"], "reason": str(e)})
                continue
        success += 1
    return {
        "timestamp": now(),
        "small_expected": tracks.attrs["small_expected"],
        "scope_candidates": len(tracks),
        "limit": limit,
        "found_files": found,
        "missing_files": len(tracks) - found,
        "success": success,
        "success_definition": "decoded_and_validated" if check_audio else "file_exists_only",
        "failed": len(failures),
        "failures": failures,
    }
