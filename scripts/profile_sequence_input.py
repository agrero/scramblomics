#!/usr/bin/env python3
"""Summarize sequence lengths without loading the collection into memory."""

from __future__ import annotations

from array import array
import argparse
import json
from pathlib import Path

import numpy as np

from protein_scramble.hpc_runner import iter_sequence_input


def profile_input(path: Path, *, max_tokens: int) -> dict[str, object]:
    """Return count, residue, and length distribution metrics for one input."""

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    lengths = array("I")
    total_residues = 0
    for record in iter_sequence_input(path):
        length = len(record.sequence)
        lengths.append(length)
        total_residues += length
    if not lengths:
        raise ValueError(f"sequence input is empty: {path}")

    values = np.frombuffer(lengths, dtype=np.uint32)
    longer_than_budget = int(np.count_nonzero(values > max_tokens))
    percentiles = np.percentile(values, (50, 90, 95, 99))
    return {
        "input_path": str(path),
        "input_bytes": path.stat().st_size,
        "sequence_count": len(lengths),
        "total_residues": total_residues,
        "length_min": int(values.min()),
        "length_max": int(values.max()),
        "length_mean": float(values.mean()),
        "length_percentiles": {
            "p50": float(percentiles[0]),
            "p90": float(percentiles[1]),
            "p95": float(percentiles[2]),
            "p99": float(percentiles[3]),
        },
        "batch_token_budget": max_tokens,
        "sequences_longer_than_batch_budget": longer_than_budget,
        "longer_than_budget_percent": 100.0 * longer_than_budget / len(lengths),
        "over_budget_sequences_are_truncated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    try:
        report = profile_input(args.input, max_tokens=args.max_tokens)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
