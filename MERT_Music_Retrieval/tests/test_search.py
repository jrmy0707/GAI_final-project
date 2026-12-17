import numpy as np
import pytest

from music_retrieval.common import RetrievalError
from music_retrieval.search import rank_vectors


def test_cosine_ties_exclusion_and_small_count():
    x = np.zeros((4, 13, 768), np.float32)
    x[:2, :, 0] = 1
    x[2, :, 1] = 1
    x[3, :, 0] = -1
    query = np.zeros((13, 768), np.float32)
    query[:, 0] = 1
    ids = np.array([9, 2, 5, 7], np.int64)
    ranked = rank_vectors(x, ids, query, 12)
    assert [int(ids[i]) for i, score in ranked] == [2, 9, 5, 7]
    assert [score for i, score in ranked] == [1, 1, 0, -1]
    assert [int(ids[i]) for i, _ in rank_vectors(x, ids, query, 0, exclude_ids=[2])] == [9, 5, 7]


@pytest.mark.parametrize("layer", [-1, 13, True, 1.0, "1"])
def test_bad_layers(layer):
    with pytest.raises(RetrievalError):
        rank_vectors(
            np.zeros((1, 13, 768), np.float32), np.array([1]), np.ones((13, 768), np.float32), layer
        )
