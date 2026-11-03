"""Hamming-distance calculations for sequences and sequence batches."""

from collections.abc import Iterable

from .errors import ValidationError
from .models import SequenceRecord


def _sequence(value: str | SequenceRecord) -> str:
    return value.sequence if isinstance(value, SequenceRecord) else value


def hamming_distance(left: str | SequenceRecord, right: str | SequenceRecord) -> int:
    """Count residue mismatches between equal-length sequences."""

    left_sequence, right_sequence = _sequence(left), _sequence(right)
    if len(left_sequence) != len(right_sequence):
        raise ValidationError("sequences must have equal length", field="sequence")
    return sum(a != b for a, b in zip(left_sequence, right_sequence))


def hamming_distance_batch(
    reference: str | SequenceRecord, candidates: Iterable[str | SequenceRecord]
) -> tuple[int, ...]:
    """Return distances from one reference to every candidate in input order."""

    return tuple(hamming_distance(reference, candidate) for candidate in candidates)


def hamming_distance_matrix(sequences: Iterable[str | SequenceRecord]) -> tuple[tuple[int, ...], ...]:
    """Return the symmetric pairwise Hamming-distance matrix."""

    values = tuple(_sequence(sequence) for sequence in sequences)
    return tuple(tuple(hamming_distance(left, right) for right in values) for left in values)
