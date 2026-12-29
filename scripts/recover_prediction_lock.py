#!/usr/bin/env python3
"""Remove a stale ledger lock after the named Slurm job has ended."""

import argparse
import json

from protein_scramble.hpc_runner import read_sequence_input
from protein_scramble.prediction_ledger import FilesystemPredictionLedger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="same stable input used by this prediction ledger")
    parser.add_argument("--run-root", required=True)
    parser.add_argument(
        "--confirm-job-ended",
        required=True,
        help="Slurm job ID recorded in the stale lock; first verify that job is no longer running",
    )
    args = parser.parse_args()
    ledger = FilesystemPredictionLedger(
        f"{args.run_root}/ledger",
        read_sequence_input(args.input),
        initialize=False,
    )
    removed = ledger.recover_stale_lock(args.confirm_job_ended)
    print(json.dumps({"stale_lock_removed": removed, "confirmed_job_id": args.confirm_job_ended}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
