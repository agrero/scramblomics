"""Small filesystem-only checkout probe used before HPC orchestration.

This module tests an atomic exclusive lock-file protocol and a single JSON
ledger. It is deliberately small and is not the production prediction ledger.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import Iterator
import uuid


class LockTimeout(TimeoutError):
    """Raised when an exclusive filesystem lock cannot be acquired in time."""


class ProbeLedger:
    """Tiny synthetic ledger for validating concurrent filesystem claims.

    Every read-modify-write operation is protected by an ``O_EXCL`` lock-file
    create. Ledger replacements use a temporary file and ``os.replace``.
    Production storage and stale-lock recovery are intentionally out of scope.
    """

    def __init__(self, root: str | Path, *, lock_timeout: float = 30.0) -> None:
        self.root = Path(root)
        self.ledger_path = self.root / "ledger.json"
        self.lock_path = self.root / "coordination.lock"
        self.lock_timeout = lock_timeout
        self.root.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _lock(self, owner: str) -> Iterator[None]:
        """Acquire a lock only if absent, using one atomic OS operation."""

        deadline = time.monotonic() + self.lock_timeout
        descriptor = None
        while descriptor is None:
            try:
                descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise LockTimeout(f"timed out waiting for {self.lock_path}")
                time.sleep(0.01)
        try:
            os.write(descriptor, owner.encode("utf-8"))
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = None
            yield
        finally:
            if descriptor is not None:
                os.close(descriptor)
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass

    def initialize(self, sequence_count: int) -> None:
        """Create the synthetic pending ledger, or validate an existing one."""

        if sequence_count < 1:
            raise ValueError("sequence_count must be positive")
        with self._lock(f"init:{os.getpid()}:{uuid.uuid4().hex}"):
            if self.ledger_path.exists():
                ledger = self._read()
                if len(ledger["records"]) != sequence_count:
                    raise ValueError("existing ledger has a different sequence count")
                return
            records = [
                {"sequence_id": f"probe-{index:08d}", "status": "pending", "owner": None}
                for index in range(sequence_count)
            ]
            self._write({"records": records})

    def claim(self, owner: str, batch_size: int) -> tuple[str, ...]:
        """Atomically claim up to ``batch_size`` pending synthetic IDs."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._lock(owner):
            ledger = self._read()
            claimed = []
            for record in ledger["records"]:
                if record["status"] == "pending":
                    record["status"] = "claimed"
                    record["owner"] = owner
                    claimed.append(record["sequence_id"])
                    if len(claimed) == batch_size:
                        break
            self._write(ledger)
            return tuple(claimed)

    def check_in(self, owner: str, sequence_ids: tuple[str, ...]) -> None:
        """Mark the caller's claimed IDs successful under the same lock."""

        with self._lock(owner):
            ledger = self._read()
            by_id = {record["sequence_id"]: record for record in ledger["records"]}
            for sequence_id in sequence_ids:
                record = by_id[sequence_id]
                if record["status"] != "claimed" or record["owner"] != owner:
                    raise RuntimeError(f"{owner} does not own claim {sequence_id}")
                record["status"] = "success"
                record["owner"] = None
            self._write(ledger)

    def snapshot(self) -> dict:
        """Return the complete small ledger for probe reporting and assertions."""

        with self._lock(f"snapshot:{os.getpid()}:{uuid.uuid4().hex}"):
            return self._read()

    def _read(self) -> dict:
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def _write(self, ledger: dict) -> None:
        temporary = self.root / f".ledger-{os.getpid()}-{uuid.uuid4().hex}.tmp"
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(ledger, handle, separators=(",", ":"), sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.ledger_path)


def run_probe_worker(
    root: str,
    run_id: str,
    worker_number: int,
    batch_size: int,
    output,
    prediction_delay: float = 0.001,
    lock_timeout: float = 30.0,
) -> None:
    """Claim and check in batches until no pending synthetic IDs remain."""

    ledger = ProbeLedger(root, lock_timeout=lock_timeout)
    owner = f"{run_id}:{os.getpid()}:{worker_number}"
    claimed_all: list[str] = []
    lock_rounds = 0
    while True:
        claimed = ledger.claim(owner, batch_size)
        lock_rounds += 1
        if not claimed:
            break
        claimed_all.extend(claimed)
        # Keep this outside the lock, as real inference will be.
        time.sleep(prediction_delay)
        ledger.check_in(owner, claimed)
        lock_rounds += 1
    output.put({"owner": owner, "claimed": claimed_all, "ledger_operations": lock_rounds})


def summarize_ledger(ledger: dict) -> dict[str, int | bool]:
    """Summarize unique ownership and completion invariants for the probe."""

    records = ledger["records"]
    ids = [record["sequence_id"] for record in records]
    return {
        "sequence_count": len(records),
        "unique_sequence_ids": len(set(ids)),
        "success_count": sum(record["status"] == "success" for record in records),
        "claimed_count": sum(record["status"] == "claimed" for record in records),
        "pending_count": sum(record["status"] == "pending" for record in records),
        "all_accounted_for": all(record["status"] in {"success", "claimed", "pending"} for record in records),
    }
