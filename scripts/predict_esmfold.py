#!/usr/bin/env python3
"""Run one deadline-aware ESMFold prediction job on a single Slurm node."""

from __future__ import annotations

import argparse
import json
import os
import time

from protein_scramble.hpc_runner import read_sequence_input, run_esmfold_job
from protein_scramble.prediction import ESMFoldSettings


def parser() -> argparse.ArgumentParser:
    """Build the production prediction CLI parser and its safe defaults."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA, two-column TSV, or Parquet sequence input")
    parser.add_argument("--run-root", required=True, help="shared directory for the ledger, shards, and reports")
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}"))
    parser.add_argument("--deadline-epoch", type=float, default=_deadline_from_environment())
    parser.add_argument("--time-reserve-seconds", type=float, default=300)
    parser.add_argument("--devices", default=None, help="comma-separated device IDs; defaults to visible CUDA devices")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--claim-batch-size", type=int, default=128)
    parser.add_argument("--sequences-per-second-estimate", type=float, default=1.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--error-burst-count", type=int, default=8)
    parser.add_argument("--error-burst-window-seconds", type=float, default=300)
    parser.add_argument("--model-name", default="facebook/esmfold_v1")
    parser.add_argument("--model-revision")
    parser.add_argument("--cache-dir")
    parser.add_argument("--num-recycles", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--precision", choices=("float32",), default="float32")
    return parser


def main() -> int:
    argument_parser = parser()
    args = argument_parser.parse_args()

    if args.deadline_epoch is None:
        argument_parser.error("--deadline-epoch or SLURM_JOB_END_TIME is required")
    if args.devices:
        devices = tuple(item.strip() for item in args.devices.split(",") if item.strip())
    else:
        count = int(os.environ.get("SLURM_GPUS_ON_NODE", "1"))
        devices = tuple(f"cuda:{index}" for index in range(count))
    records = read_sequence_input(args.input)
    report = run_esmfold_job(
        records,
        run_root=args.run_root,
        job_id=args.job_id,
        deadline_epoch=args.deadline_epoch,
        settings=ESMFoldSettings(
            model_name=args.model_name,
            revision=args.model_revision,
            cache_dir=args.cache_dir,
            num_recycles=args.num_recycles,
            chunk_size=args.chunk_size,
            precision=args.precision,
        ),
        devices=devices,
        max_tokens=args.max_tokens,
        claim_batch_size=args.claim_batch_size,
        time_reserve_seconds=args.time_reserve_seconds,
        sequences_per_second_estimate=args.sequences_per_second_estimate,
        max_attempts=args.max_attempts,
        error_burst_count=args.error_burst_count,
        error_burst_window_seconds=args.error_burst_window_seconds,
    )
    print(json.dumps(report, sort_keys=True, indent=2))
    return _exit_code(report)


def _exit_code(report: dict) -> int:
    """Report terminal prediction failures or storage mismatches to Slurm."""

    audit = report.get("job_shard_audit", {})
    counts = report.get("ledger_counts", {})
    if not audit.get("ok", False) or counts.get("failure", 0):
        return 2
    return 0


def _deadline_from_environment() -> float | None:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value:
        return float(value)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
