#!/usr/bin/env python3
"""Requeue terminal sequence failures for an intentional later retry."""

from __future__ import annotations

import argparse
import json

from protein_scramble.hpc_runner import read_sequence_input
from protein_scramble.prediction_ledger import FilesystemPredictionLedger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="same stable input used for prediction")
    parser.add_argument("--run-root", required=True, help="existing prediction run root")
    args = parser.parse_args()

    records = read_sequence_input(args.input)
    ledger = FilesystemPredictionLedger(f"{args.run_root}/ledger", records)
    retried = ledger.retry_failed()
    print(
        json.dumps(
            {"requeued_for_retry": retried, "ledger_counts": ledger.counts()},
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
