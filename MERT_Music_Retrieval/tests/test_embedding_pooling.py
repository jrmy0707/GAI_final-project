import numpy as np
import pytest

from music_retrieval.common import RetrievalError
from music_retrieval.embedding import aggregate


def test_duration_weighting_then_normalize():
    values = np.zeros((2, 13, 768), np.float32)
    values[0, :, 0] = 2
    values[1, :, 1] = 4
    actual = aggregate(values, [24000, 72000])
    expected = np.array([0.5, 3], np.float32)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(actual[:, :2], np.tile(expected, (13, 1)), atol=1e-7)
    assert np.all(actual[:, 2:] == 0)


@pytest.mark.parametrize("invalid", ["nan", "inf", "zero"])
def test_one_bad_layer_rejects_entire_song(invalid):
    values = np.ones((1, 13, 768), np.float32)
    values[0, 3, :] = {"nan": np.nan, "inf": np.inf, "zero": 0}[invalid]
    with pytest.raises(RetrievalError):
        aggregate(values, [120000])
