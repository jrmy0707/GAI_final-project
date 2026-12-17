import numpy as np
import pytest

from music_retrieval.common import RetrievalError
from music_retrieval.playlist import rank_playlist, standardize


def test_population_zscore_and_full_candidate_calibration():
    ids = np.array([8, 3, 5, 1], np.int64)
    a = np.array([0.9, 0.8, 0.1, -0.4], np.float32)
    t = np.array([0.1, -0.8, 0.7, 0.9], np.float32)
    result = rank_playlist(ids, a, t, 0.5, 4)
    expected = 0.5 * (
        (a.astype("float64") - a.mean(dtype="float64")) / a.std(dtype="float64")
    ) + 0.5 * ((t.astype("float64") - t.mean(dtype="float64")) / t.std(dtype="float64"))
    order = np.lexsort((ids, -expected))
    assert [r["track_id"] for r in result["results"]] == ids[order].tolist()
    np.testing.assert_allclose([r["fusion_score"] for r in result["results"]], expected[order])
    short = rank_playlist(ids, a, t, 0.5, 2)
    assert short["results"] == result["results"][:2]
    assert short["calibration"] == result["calibration"]
    assert short["calibration"]["audio"]["ddof"] == 0


@pytest.mark.parametrize("weight,expected", [(0, [1, 2, 3]), (1, [3, 2, 1])])
def test_endpoints_and_unique_short_playlists(weight, expected):
    result = rank_playlist([3, 1, 2], [0.1, 0.9, 0.5], [0.9, 0.1, 0.5], weight, 10)
    assert [r["track_id"] for r in result["results"]] == expected
    assert len(result["results"]) == 3


def test_equal_scores_and_near_zero_standard_deviation():
    result = rank_playlist([9, 2, 5], [0.7] * 3, [0.2] * 3, 0.5, 3)
    assert [r["track_id"] for r in result["results"]] == [2, 5, 9]
    assert all(r["fusion_score"] == 0 for r in result["results"])
    assert result["calibration"]["audio"]["degenerate"]
    z, stats = standardize(np.array([1, 1 + 1e-8], np.float64))
    np.testing.assert_array_equal(z, [0, 0])
    assert stats["degenerate"]


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), True])
def test_invalid_weights(weight):
    with pytest.raises(RetrievalError):
        rank_playlist([1], [1], [1], weight)
