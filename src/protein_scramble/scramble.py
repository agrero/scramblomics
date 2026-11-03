"""Bounded, reproducible sequence scrambling."""

import random
from collections.abc import Iterable

from .errors import ValidationError


def scramble_sequence(
    sequence: str,
    mutable_positions: Iterable[int],
    *,
    max_permutations: int,
    seed: int | None = None,
) -> tuple[str, ...]:
    """Return at most ``max_permutations`` unique shuffles of selected residues.

    Positions outside ``mutable_positions`` are copied byte-for-byte. The
    function samples without attempting to enumerate the full factorial space,
    so an accidentally enormous mutable region remains bounded.
    """

    if max_permutations < 1:
        raise ValidationError("must be positive", field="max_permutations")
    positions = tuple(mutable_positions)
    if len(set(positions)) != len(positions) or any(pos < 0 or pos >= len(sequence) for pos in positions):
        raise ValidationError("must contain unique in-range indices", field="mutable_positions")
    if len(positions) < 2:
        return (sequence,)
    source = tuple(sequence[pos] for pos in positions)
    rng = random.Random(seed)
    results: set[str] = set()
    while len(results) < max_permutations:
        shuffled = list(source)
        rng.shuffle(shuffled)
        chars = list(sequence)
        for position, residue in zip(positions, shuffled):
            chars[position] = residue
        results.add("".join(chars))
        if len(results) == _unique_permutation_count(source):
            break
    return tuple(sorted(results))


def _unique_permutation_count(values: tuple[str, ...]) -> int:
    """Return the number of unique permutations without constructing them."""

    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    result = 1
    for count in range(2, len(values) + 1):
        result *= count
    for count in counts.values():
        for divisor in range(2, count + 1):
            result //= divisor
    return result
