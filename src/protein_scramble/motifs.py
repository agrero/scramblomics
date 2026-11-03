"""Bounded motif matching and secondary-structure statistics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .errors import ValidationError
from .models import MotifResult, SecondaryStructureRecord, SequenceRecord


@dataclass(frozen=True, slots=True)
class MotifMatch:
    """One stable sequence-row and zero-based motif-window match."""

    sequence_id: str
    start_position: int
    motif: str

    @property
    def row_id(self) -> str:
        """Return a stable identifier independent of input row ordering."""

        return f"{self.sequence_id}:{self.start_position}"


def find_motif_matches(
    records: Iterable[SequenceRecord], motif: str, *, wildcard: str = "X"
) -> tuple[MotifMatch, ...]:
    """Find overlapping motif windows, with ``X`` matching any residue."""

    motif = motif.upper()
    if not motif or wildcard not in "ABCDEFGHIJKLMNOPQRSTUVWXYZX":
        raise ValidationError("must be a non-empty valid motif", field="motif")
    matches = []
    for record in records:
        sequence = record.sequence
        for start in range(0, len(sequence) - len(motif) + 1):
            window = sequence[start : start + len(motif)]
            if all(expected == wildcard or expected == actual for expected, actual in zip(motif, window)):
                matches.append(MotifMatch(record.sequence_id, start, motif))
    return tuple(matches)


def summarize_motif_matches(matches: Iterable[MotifMatch]) -> MotifResult:
    """Convert matches into the Phase 1 aggregate motif record."""

    matches = tuple(matches)
    if not matches:
        raise ValidationError("cannot summarize an empty match set", field="matches")
    return MotifResult(matches[0].motif, matches[0].start_position, tuple(dict.fromkeys(match.sequence_id for match in matches)))


def motif_position_statistics(
    matches: Iterable[MotifMatch], annotations: Mapping[str, SecondaryStructureRecord]
) -> dict[int, dict[str, int]]:
    """Count labels at each motif-relative position across matched windows."""

    result: dict[int, dict[str, int]] = {}
    for match in matches:
        annotation = annotations.get(match.sequence_id)
        if annotation is None:
            continue
        for relative_position in range(len(match.motif)):
            absolute_position = match.start_position + relative_position
            if absolute_position >= len(annotation.labels):
                continue
            label = annotation.labels[absolute_position]
            position_counts = result.setdefault(relative_position, {})
            position_counts[label] = position_counts.get(label, 0) + 1
    return result


def write_motif_results_parquet(matches: Iterable[MotifMatch], path: str | Path) -> None:
    """Write stable motif match rows to Parquet with an installed engine."""

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Parquet output requires pandas and a parquet engine") from exc
    frame = pd.DataFrame(
        [{"row_id": match.row_id, "sequence_id": match.sequence_id, "start_position": match.start_position, "motif": match.motif} for match in matches]
    )
    try:
        frame.to_parquet(path, index=False)
    except ImportError as exc:
        raise RuntimeError("Parquet output requires an engine such as pyarrow") from exc
