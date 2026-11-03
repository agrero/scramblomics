import numpy as np

from protein_scramble.structure_analysis import pairwise_distances


def test_distance_vector_has_expected_length():
    values = pairwise_distances(np.zeros((4, 3)))
    assert len(values) == 6
