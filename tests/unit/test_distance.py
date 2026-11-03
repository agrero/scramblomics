from protein_scramble.distance import hamming_distance, hamming_distance_batch, hamming_distance_matrix


def test_hamming_distance_counts_residue_mismatches():
    assert hamming_distance("ACDE", "ACDF") == 1


def test_hamming_distance_handles_batch_matrix():
    values = ("AAAA", "AAAB", "AABB")
    assert hamming_distance_batch(values[0], values[1:]) == (1, 2)
    assert hamming_distance_matrix(values) == ((0, 1, 2), (1, 0, 1), (2, 1, 0))
