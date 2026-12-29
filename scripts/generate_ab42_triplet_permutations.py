#!/usr/bin/env python3
"""Generate reproducible samples of full-length Aβ42 triplet permutations.

The 42-residue source is split into fourteen consecutive triplets. Each output
sequence uses every triplet exactly once, preserving the residue order inside
each triplet while permuting triplet positions. The original ordering is
excluded. ``permutation_rank`` makes samples reproducible and lets later
outputs exclude ranks emitted by earlier Parquet files.

Example::

    python scripts/generate_ab42_triplet_permutations.py \
        --output data/test-fixtures/ab42-triplet-pilot.parquet \
        --count 1000 --seed 42

For a later batch, pass every earlier output with one or more ``--exclude``
options. Generate batches serially so two invocations cannot race while
choosing ranks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile


SOURCE_SEQUENCE = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
TRIPLET_LENGTH = 3
TRIPLETS = tuple(
    SOURCE_SEQUENCE[start : start + TRIPLET_LENGTH]
    for start in range(0, len(SOURCE_SEQUENCE), TRIPLET_LENGTH)
)
PERMUTATION_COUNT = math.factorial(len(TRIPLETS))


def unrank_permutation(rank: int) -> tuple[int, ...]:
    """Return the lexicographic permutation at ``rank`` (zero-based)."""

    if not 0 <= rank < PERMUTATION_COUNT:
        raise ValueError(f"permutation rank must be in [0, {PERMUTATION_COUNT})")
    remaining = list(range(len(TRIPLETS)))
    order: list[int] = []
    for width in range(len(remaining), 0, -1):
        block_size = math.factorial(width - 1)
        position, rank = divmod(rank, block_size)
        order.append(remaining.pop(position))
    return tuple(order)


def rank_permutation(order: tuple[int, ...]) -> int:
    """Return the lexicographic rank of a permutation of triplet indices."""

    if len(order) != len(TRIPLETS) or set(order) != set(range(len(TRIPLETS))):
        raise ValueError("order must contain each triplet index exactly once")
    remaining = list(range(len(TRIPLETS)))
    rank = 0
    for width, value in zip(range(len(remaining), 0, -1), order):
        position = remaining.index(value)
        rank += position * math.factorial(width - 1)
        remaining.pop(position)
    return rank


def read_excluded_ranks(paths: list[Path]) -> set[int]:
    """Load permutation ranks from earlier generator Parquet outputs."""

    if not paths:
        return set()
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet generation requires pyarrow") from exc

    excluded: set[int] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"excluded Parquet file does not exist: {path}")
        schema_names = set(pq.read_schema(path).names)
        required = {"permutation_rank", "source_sequence"}
        if not required.issubset(schema_names):
            raise ValueError(
                f"excluded file must be a generator output with permutation_rank and source_sequence: {path}"
            )
        table = pq.read_table(path, columns=["permutation_rank", "source_sequence"])
        if set(table.column("source_sequence").to_pylist()) != {SOURCE_SEQUENCE}:
            raise ValueError(f"excluded Parquet file has a different source sequence: {path}")
        excluded.update(int(value) for value in table.column("permutation_rank").to_pylist())
    return excluded


def sample_ranks(count: int, seed: int, excluded: set[int] | None = None) -> list[int]:
    """Sample unique ranks uniformly, excluding rank zero and prior batches."""

    excluded = set(excluded or ())
    excluded.add(0)  # The original Aβ42 triplet order is intentionally omitted.
    invalid = [rank for rank in excluded if not 0 <= rank < PERMUTATION_COUNT]
    if invalid:
        raise ValueError(f"excluded rank is outside the permutation space: {invalid[0]}")
    available = PERMUTATION_COUNT - len(excluded)
    if not 1 <= count <= available:
        raise ValueError(f"count must be between 1 and the {available} available permutations")

    rng = random.Random(seed)
    chosen: list[int] = []
    chosen_set: set[int] = set()
    while len(chosen) < count:
        rank = rng.randrange(PERMUTATION_COUNT)
        if rank not in excluded and rank not in chosen_set:
            chosen.append(rank)
            chosen_set.add(rank)
    return sorted(chosen)


def generate_parquet(output: Path, *, count: int, seed: int, exclude: list[Path]) -> dict:
    """Write a sampled Parquet table and return its summary."""

    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet generation requires pyarrow") from exc

    excluded = read_excluded_ranks(exclude)
    ranks = sample_ranks(count, seed, excluded)
    schema = pa.schema(
        [
            ("sequence_id", pa.string()),
            ("sequence", pa.string()),
            ("permutation_rank", pa.int64()),
            ("triplet_order", pa.string()),
            ("source_sequence", pa.string()),
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for start in range(0, count, 8192):
                batch_ranks = ranks[start : start + 8192]
                batch_orders = [unrank_permutation(rank) for rank in batch_ranks]
                batch_sequences = [
                    "".join(TRIPLETS[index] for index in order) for order in batch_orders
                ]
                table = pa.Table.from_pydict(
                    {
                        "sequence_id": [
                            f"ab42-triplet-permutation-{rank:013d}" for rank in batch_ranks
                        ],
                        "sequence": batch_sequences,
                        "permutation_rank": batch_ranks,
                        "triplet_order": [
                            "-".join(str(index + 1) for index in order) for order in batch_orders
                        ],
                        "source_sequence": [SOURCE_SEQUENCE] * len(batch_ranks),
                    },
                    schema=schema,
                )
                writer.write_table(table, row_group_size=len(batch_ranks))
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "output": str(output),
        "count": count,
        "seed": seed,
        "excluded_prior_ranks": len(excluded),
        "permutation_space": PERMUTATION_COUNT,
        "original_order_excluded": 0 not in set(ranks),
        "sequence_length_min": len(SOURCE_SEQUENCE),
        "sequence_length_max": len(SOURCE_SEQUENCE),
        "first_sequence_id": f"ab42-triplet-permutation-{ranks[0]:013d}",
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", required=True, type=Path, help="new Parquet output path")
    result.add_argument("--count", type=int, default=1000, help="number of unique permutations (default: 1000)")
    result.add_argument("--seed", type=int, required=True, help="reproducible random seed")
    result.add_argument(
        "--exclude",
        action="append",
        type=Path,
        default=[],
        help="earlier generator Parquet file whose permutation ranks must be excluded; repeat as needed",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        summary = generate_parquet(args.output, count=args.count, seed=args.seed, exclude=args.exclude)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
