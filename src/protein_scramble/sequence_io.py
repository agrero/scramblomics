"""Small, dependency-light sequence file readers and writers.

FASTA is the interchange format. A two-column tab-separated format is also
supported for simple indexed datasets. Parquet support is optional and is
loaded only when a parquet engine is available.
"""

from pathlib import Path
from typing import Iterable, Iterator

from .errors import ValidationError
from .models import SequenceRecord


def read_fasta(path: str | Path) -> Iterator[SequenceRecord]:
    """Yield validated records from a FASTA file.

    The first whitespace-delimited token after ``>`` is the sequence ID.
    Multi-line FASTA sequences are joined before validation.
    """

    current_id: str | None = None
    chunks: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    yield SequenceRecord(current_id, "".join(chunks))
                current_id = line[1:].split(maxsplit=1)[0] if line[1:].strip() else None
                if current_id is None:
                    raise ValidationError("FASTA header requires an identifier", field=f"line {line_number}")
                chunks = []
            else:
                if current_id is None:
                    raise ValidationError("sequence data appears before a FASTA header", field=f"line {line_number}")
                chunks.append(line)
    if current_id is not None:
        yield SequenceRecord(current_id, "".join(chunks))


def read_tsv(path: str | Path) -> Iterator[SequenceRecord]:
    """Yield records from a two-column ``sequence_id<TAB>sequence`` file."""

    with Path(path).open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise ValidationError("expected exactly two tab-separated fields", field=f"line {line_number}")
            yield SequenceRecord(fields[0], fields[1])


def read_parquet(path: str | Path) -> Iterator[SequenceRecord]:
    """Yield records from parquet columns ``sequence_id`` and ``sequence``.

    Pandas is intentionally optional; an informative error is raised when no
    parquet engine is installed.
    """

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("parquet input requires pandas and a parquet engine") from exc
    frame = pd.read_parquet(path, columns=["sequence_id", "sequence"])
    for row in frame.itertuples(index=False):
        yield SequenceRecord(row.sequence_id, row.sequence)


def write_fasta(records: Iterable[SequenceRecord], path: str | Path) -> None:
    """Write records to FASTA while preserving their identifiers."""

    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f">{record.sequence_id}\n{record.sequence}\n")


def write_tsv(records: Iterable[SequenceRecord], path: str | Path) -> None:
    """Write records to a two-column tab-separated file."""

    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f"{record.sequence_id}\t{record.sequence}\n")
