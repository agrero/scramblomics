from protein_scramble.scramble import scramble_sequence


def test_scrambler_preserves_unmasked_prefix_and_suffix():
    values = scramble_sequence("AAAABCDEFZZ", range(4, 9), max_permutations=10, seed=4)
    assert all(value[:4] == "AAAA" and value[9:] == "ZZ" for value in values)


def test_scrambler_never_exceeds_declared_permutation_limit():
    assert len(scramble_sequence("ABCDE", range(5), max_permutations=3, seed=1)) <= 3


def test_scrambler_is_deterministic_with_seed():
    args = ("ABCDE", (0, 1, 2, 3, 4))
    assert scramble_sequence(*args, max_permutations=5, seed=9) == scramble_sequence(*args, max_permutations=5, seed=9)
