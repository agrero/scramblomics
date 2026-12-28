#!/usr/bin/env python3
"""Probe atomic filesystem checkout with synthetic IDs and no GPU/model.

Run multiple copies at once with the same ``--root`` to exercise cross-job
coordination on a shared filesystem. Each copy also starts several local
processes to contend for claims.

Example on a development filesystem::

    python scripts/probe_filesystem_claims.py --root /tmp/claim-probe --reset \
        --sequences 100 --workers 4 --batch-size 5

For an SDSC check, run this command concurrently in two allocated jobs with
the same persistent ``--root`` and without ``--reset``. Use a new root for each
probe experiment. A local pass does not establish SDSC filesystem guarantees.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import sys
import uuid

from protein_scramble.filesystem_claim_probe import ProbeLedger, run_probe_worker, summarize_ledger


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", required=True, type=Path, help="shared probe directory")
    result.add_argument("--sequences", type=int, default=100, help="number of synthetic IDs in a new ledger")
    result.add_argument("--workers", type=int, default=4, help="local processes competing within this job")
    result.add_argument("--batch-size", type=int, default=5, help="IDs claimed per checkout operation")
    result.add_argument("--prediction-delay", type=float, default=0.001, help="seconds spent outside lock per claimed batch")
    result.add_argument("--lock-timeout", type=float, default=30.0)
    result.add_argument("--run-id", help="owner label; defaults to Slurm job ID or a unique local ID")
    result.add_argument("--reset", action="store_true", help="remove and recreate this probe root; never use during a shared run")
    result.add_argument("--report", type=Path, help="optional report path; defaults under ROOT/reports")
    return result


def run(args: argparse.Namespace) -> dict:
    """Initialize or join the ledger and run local competing claimers."""

    if args.workers < 1 or args.batch_size < 1 or args.sequences < 1:
        raise ValueError("workers, batch-size, and sequences must be positive")
    if args.prediction_delay < 0 or args.lock_timeout <= 0:
        raise ValueError("prediction-delay must be non-negative and lock-timeout positive")
    if args.reset and args.root.exists():
        shutil.rmtree(args.root)
    args.root.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id or os.environ.get("SLURM_JOB_ID") or f"local-{uuid.uuid4().hex[:12]}"
    ledger = ProbeLedger(args.root, lock_timeout=args.lock_timeout)
    ledger.initialize(args.sequences)

    context = mp.get_context("spawn")
    output = context.Queue()
    processes = [
        context.Process(
            target=run_probe_worker,
            args=(str(args.root), run_id, number, args.batch_size, output, args.prediction_delay, args.lock_timeout),
        )
        for number in range(args.workers)
    ]
    for process in processes:
        process.start()

    worker_reports = []
    for _ in processes:
        try:
            worker_reports.append(output.get(timeout=args.lock_timeout * 2))
        except queue.Empty as exc:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            raise RuntimeError("worker timed out before reporting; inspect coordination.lock and process status") from exc
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"probe worker exited with status {process.exitcode}")

    snapshot = ledger.snapshot()
    summary = summarize_ledger(snapshot)
    claimed_ids = [sequence_id for worker in worker_reports for sequence_id in worker["claimed"]]
    summary["duplicate_claim_count"] = len(claimed_ids) - len(set(claimed_ids))
    successful_ids = {record["sequence_id"] for record in snapshot["records"] if record["status"] == "success"}
    summary["all_local_claims_checked_in"] = set(claimed_ids).issubset(successful_ids)
    summary["pass"] = (
        summary["unique_sequence_ids"] == summary["sequence_count"]
        and summary["duplicate_claim_count"] == 0
        and summary["all_local_claims_checked_in"]
    )
    summary["ledger_complete_at_report_time"] = summary["success_count"] == summary["sequence_count"]
    report = {
        "probe": "filesystem_claims",
        "run_id": run_id,
        "root": str(args.root.resolve()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "sequence_count": args.sequences,
            "workers": args.workers,
            "batch_size": args.batch_size,
            "prediction_delay_seconds": args.prediction_delay,
            "lock_timeout_seconds": args.lock_timeout,
        },
        "summary": summary,
        "workers": worker_reports,
    }
    report_path = args.report or args.root / "reports" / f"{run_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(f"Report: {report_path}")
    return report


def main() -> int:
    """Run the filesystem claim probe."""

    try:
        report = run(parser().parse_args())
    except Exception as exc:
        print(f"ERROR: filesystem claim probe failed: {exc}", file=sys.stderr)
        return 1
    return 0 if report["summary"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
