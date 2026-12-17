from __future__ import annotations

import numpy as np

from .common import RetrievalError, validate_vectors


def rank_vectors(embeddings, track_ids, query_layers, layer: int, top_k: int = 5, exclude_ids=()):
    if type(layer) is not int or not 0 <= layer <= 12:
        raise RetrievalError("layer 必須為 0–12 的整數")
    if type(top_k) is not int or top_k <= 0:
        raise RetrievalError("top_k 必須為正整數")
    validate_vectors(np.asarray(query_layers), (13, 768))
    scores = embeddings[:, layer, :] @ query_layers[layer]
    if not np.isfinite(scores).all():
        raise RetrievalError("搜尋出現非有限分數")
    excluded = set(exclude_ids)
    rows = np.array(
        [i for i, tid in enumerate(track_ids) if int(tid) not in excluded], dtype=np.int64
    )
    order = np.lexsort((track_ids[rows], -scores[rows]))
    return [(int(i), float(scores[i])) for i in rows[order[:top_k]]]


def search(store, query_layers, layer: int, top_k=5, exclude_ids=()):
    ranked = rank_vectors(
        store.embeddings, store.track_ids, query_layers, layer, top_k, exclude_ids
    )
    results = []
    for rank, (i, score) in enumerate(ranked, 1):
        track = store.tracks.iloc[i]
        results.append(
            {
                "rank": rank,
                "track_id": int(track["track_id"]),
                "title": str(track["title"]),
                "artist": str(track["artist"]),
                "genre_top": str(track["genre_top"]),
                "score": score,
            }
        )
    return results
