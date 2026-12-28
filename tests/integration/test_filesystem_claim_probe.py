"""GPU-free checks for filesystem checkout coordination."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from protein_scramble.filesystem_claim_probe import LockTimeout, ProbeLedger


_SCRIPT = Path(__file__).parents[2] / "scripts" / "probe_filesystem_claims.py"


def test_claim_probe_competing_processes_never_claim_same_ids(tmp_path):
    root = tmp_path / "shared-probe"
    env = os.environ.copy()
    source_root = str(Path(__file__).parents[2] / "src")
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    commands = [
        [
            sys.executable,
            str(_SCRIPT),
            "--root",
            str(root),
            "--sequences",
            "80",
            "--workers",
            "3",
            "--batch-size",
            "2",
            "--prediction-delay",
            "0.003",
            "--run-id",
            f"contender-{index}",
        ]
        for index in range(2)
    ]
    processes = [subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for command in commands]
    results = [process.communicate(timeout=30) + (process.returncode,) for process in processes]

    for stdout, stderr, returncode in results:
        assert returncode == 0, f"stdout={stdout}\nstderr={stderr}"
    reports = [json.loads((root / "reports" / f"contender-{index}.json").read_text()) for index in range(2)]
    claimed_ids = [
        sequence_id
        for report in reports
        for worker in report["workers"]
        for sequence_id in worker["claimed"]
    ]
    assert len(claimed_ids) == 80
    assert len(set(claimed_ids)) == 80
    ledger = ProbeLedger(root).snapshot()
    assert all(record["status"] == "success" for record in ledger["records"])


def test_claim_probe_lock_timeout_is_reported(tmp_path):
    ledger = ProbeLedger(tmp_path, lock_timeout=0.02)
    ledger.lock_path.write_text("held-by-test", encoding="utf-8")

    with pytest.raises(LockTimeout):
        ledger.initialize(2)


def test_claim_probe_checkin_rejects_claim_owned_by_another_worker(tmp_path):
    ledger = ProbeLedger(tmp_path)
    ledger.initialize(2)
    claimed = ledger.claim("owner-a", 1)

    with pytest.raises(RuntimeError, match="does not own claim"):
        ledger.check_in("owner-b", claimed)

    ledger.check_in("owner-a", claimed)
    snapshot = ledger.snapshot()
    assert sum(record["status"] == "success" for record in snapshot["records"]) == 1
