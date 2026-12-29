"""Filesystem-backed fixed-width ledger for resumable prediction jobs.

Sequence state is indexed by stable input order in one memory-mapped binary
file. A short exclusive-create lock protects reads and updates. Retry work is
kept in a compact append-only integer queue, avoiding one file per sequence.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Iterator, Mapping, Sequence
import uuid

import numpy as np

from .errors import ProcessingError
from .models import SequenceRecord


STATUS_PENDING = 0
STATUS_CLAIMED = 1
STATUS_SUCCESS = 2
STATUS_FAILURE = 3
_STATUS_NAMES = {STATUS_PENDING: "pending", STATUS_CLAIMED: "claimed", STATUS_SUCCESS: "success", STATUS_FAILURE: "failure"}
_ROW_DTYPE = np.dtype(
    [
        ("status", "u1"),
        ("attempts", "<u2"),
        ("owner", "<u4"),
        ("shard", "<u4"),
        ("row", "<u8"),
        ("error_offset", "<u8"),
    ]
)


class LedgerLockTimeout(TimeoutError):
    """Raised when another job holds the shared prediction ledger lock."""


class PendingShardAudit(ProcessingError):
    """Raised when finished shard output must be reconciled before new claims."""


class FilesystemPredictionLedger:
    """Coordinate sequence claims and completions in a fixed-size state file.

    The caller supplies records in the same stable order on every run. The
    ledger fingerprints IDs and sequences to reject changed or reordered
    inputs. A claim operation reserves a bounded batch atomically; inference
    and shard writes happen outside the ledger lock.

    ``deadline_epoch`` is an absolute Unix time. Expired claims can be
    reclaimed after the deadline plus a caller-selected grace period. The
    ledger never guesses that a live job has disappeared while its deadline is
    still in the future.
    """

    def __init__(
        self,
        root: str | Path,
        records: Sequence[SequenceRecord],
        *,
        lock_timeout: float = 60.0,
        initialize: bool = True,
    ) -> None:
        if not records:
            raise ValueError("at least one sequence record is required")
        if lock_timeout <= 0:
            raise ValueError("lock_timeout must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "sequence-state.bin"
        self.metadata_path = self.root / "ledger.json"
        self.retry_path = self.root / "retry-queue.bin"
        self.error_path = self.root / "errors.jsonl"
        self.lock_path = self.root / "coordination.lock"
        self.recovery_lock_path = self.root / "coordination.recovery.lock"
        self.lock_timeout = lock_timeout
        self.record_count = len(records)
        self.input_fingerprint = _fingerprint(records)
        if initialize:
            self._initialize()

    def _initialize(self) -> None:
        with self._lock("ledger-init", deadline_epoch=time.time() + 600):
            if self.metadata_path.exists():
                metadata = self._read_metadata()
                if metadata["record_count"] != self.record_count or metadata["input_fingerprint"] != self.input_fingerprint:
                    raise ProcessingError("ledger input count or fingerprint does not match this sequence input")
                expected_bytes = self.record_count * _ROW_DTYPE.itemsize
                if not self.state_path.exists() or self.state_path.stat().st_size != expected_bytes:
                    raise ProcessingError("prediction ledger state file is missing or has an invalid size")
                return
            if self.state_path.exists():
                raise ProcessingError("ledger state exists without ledger metadata")
            state = np.memmap(self.state_path, dtype=_ROW_DTYPE, mode="w+", shape=(self.record_count,))
            state[:] = np.zeros((), dtype=_ROW_DTYPE)
            state.flush()
            _fsync_file(self.state_path)
            del state
            self.retry_path.touch(exist_ok=True)
            self.error_path.touch(exist_ok=True)
            self._write_metadata(
                {
                    "schema_version": 1,
                    "record_count": self.record_count,
                    "input_fingerprint": self.input_fingerprint,
                    "next_index": 0,
                    "retry_cursor": 0,
                    "next_owner_token": 1,
                    "jobs": {},
                }
            )

    @contextmanager
    def _lock(self, owner: str, *, deadline_epoch: float | None = None) -> Iterator[None]:
        """Acquire the tested exclusive-create lock for one short ledger edit."""

        lock_deadline = time.monotonic() + self.lock_timeout
        lock_payload = json.dumps(
            {
                "owner": owner,
                "pid": os.getpid(),
                "host": os.uname().nodename,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "deadline_epoch": deadline_epoch,
            },
            sort_keys=True,
        ).encode("utf-8")
        descriptor = None
        while descriptor is None:
            if self.recovery_lock_path.exists():
                if time.monotonic() >= lock_deadline:
                    raise LedgerLockTimeout(f"prediction ledger lock recovery is in progress: {self.recovery_lock_path}")
                time.sleep(0.02)
                continue
            try:
                descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                if self.recovery_lock_path.exists():
                    os.close(descriptor)
                    descriptor = None
                    try:
                        self.lock_path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
            except FileExistsError:
                if time.monotonic() >= lock_deadline:
                    try:
                        holder = self.lock_path.read_text(encoding="utf-8")
                    except (FileNotFoundError, OSError):
                        holder = "lock owner metadata unavailable"
                    raise LedgerLockTimeout(f"timed out waiting for prediction ledger lock {self.lock_path}: {holder}")
                time.sleep(0.02)
        try:
            os.write(descriptor, lock_payload)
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

    def recover_stale_lock(self, expected_job_id: str) -> bool:
        """Remove a lock owned by a job the operator has confirmed ended.

        ``expected_job_id`` must match the Slurm job ID recorded by the lock
        owner. The recovery marker prevents new ledger operations from racing
        the inspection and removal.
        """

        if not expected_job_id:
            raise ValueError("expected_job_id must be non-empty")
        try:
            metadata = self._read_metadata()
        except (OSError, json.JSONDecodeError) as exc:
            raise ProcessingError("prediction ledger metadata is unavailable; refusing lock recovery") from exc
        if metadata.get("record_count") != self.record_count or metadata.get("input_fingerprint") != self.input_fingerprint:
            raise ProcessingError("input does not match the ledger; refusing lock recovery")
        marker = json.dumps(
            {"expected_job_id": expected_job_id, "pid": os.getpid(), "created_at": time.time()},
            sort_keys=True,
        ).encode("utf-8")
        try:
            descriptor = os.open(
                self.recovery_lock_path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError as exc:
            raise LedgerLockTimeout(f"another lock recovery is active: {self.recovery_lock_path}") from exc
        try:
            os.write(descriptor, marker)
            os.fsync(descriptor)
            os.close(descriptor)
            descriptor = -1
            try:
                payload = json.loads(self.lock_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return False
            except (OSError, json.JSONDecodeError) as exc:
                raise ProcessingError("coordination lock metadata is unreadable; refusing to remove it") from exc
            if payload.get("slurm_job_id") != expected_job_id:
                raise ProcessingError(
                    "coordination lock owner does not match the confirmed Slurm job ID "
                    f"{expected_job_id!r}"
                )
            self.lock_path.unlink()
            return True
        finally:
            if descriptor != -1:
                os.close(descriptor)
            try:
                self.recovery_lock_path.unlink()
            except FileNotFoundError:
                pass

    def register_job(self, job_id: str, *, deadline_epoch: float, shard_path: str | None = None) -> int:
        """Register this Slurm/local run and return its unique ledger owner token."""

        if not job_id or deadline_epoch <= time.time():
            raise ValueError("job_id must be non-empty and deadline_epoch must be in the future")
        with self._lock(f"register:{job_id}", deadline_epoch=deadline_epoch):
            metadata = self._read_metadata()
            if any(
                job.get("kind") == "compaction" and job.get("status") in {"running", "publishing"}
                for job in metadata["jobs"].values()
            ):
                raise ProcessingError("prediction jobs cannot register during shard compaction")
            if any(
                job.get("audit_status") == "pending"
                for job in metadata["jobs"].values()
            ):
                raise ProcessingError("prediction jobs cannot register while a finished shard needs reconciliation")
            token = int(metadata["next_owner_token"])
            if token > np.iinfo(np.uint32).max:
                raise ProcessingError("prediction ledger exhausted its owner-token space")
            metadata["next_owner_token"] = token + 1
            metadata["jobs"][str(token)] = {
                "job_id": job_id,
                "deadline_epoch": float(deadline_epoch),
                "status": "running",
                "kind": "prediction",
                "shard_active": True,
                "registered_at": time.time(),
                "shard_path": shard_path,
                "audit_status": "not_required",
            }
            self._write_metadata(metadata)
            return token

    def register_compaction(self, job_id: str, *, shard_path: str | Path, mapping_path: str | Path) -> int:
        """Reserve an exclusive maintenance token for a full shard compaction."""

        with self._lock(f"register-compaction:{job_id}"):
            metadata = self._read_metadata()
            active = [
                (token, job)
                for token, job in metadata["jobs"].items()
                if job.get("kind") == "compaction" and job.get("status") in {"running", "publishing"}
            ]
            if active:
                raise ProcessingError("a shard compaction is already running or awaiting recovery")
            running_predictions = [job for job in metadata["jobs"].values() if job.get("kind", "prediction") == "prediction" and job.get("status") == "running"]
            if running_predictions:
                raise ProcessingError("shard compaction requires all prediction jobs to finish first")
            if any(job.get("audit_status") == "pending" for job in metadata["jobs"].values()):
                raise ProcessingError("shard compaction requires pending shard reconciliation to finish")
            token = int(metadata["next_owner_token"])
            if token > np.iinfo(np.uint32).max:
                raise ProcessingError("prediction ledger exhausted its owner-token space")
            metadata["next_owner_token"] = token + 1
            metadata["jobs"][str(token)] = {
                "job_id": job_id,
                "deadline_epoch": None,
                "status": "running",
                "kind": "compaction",
                "shard_active": True,
                "registered_at": time.time(),
                "shard_path": str(shard_path),
                "mapping_path": str(mapping_path),
            }
            self._write_metadata(metadata)
            return token

    def publish_compaction(self, owner_token: int, row_mapping) -> int:
        """Atomically repoint successful ledger rows to a fully written shard.

        The maintenance state is first marked ``publishing`` while both old
        and new shards remain active. Repeating this method after interruption
        reapplies the mapping and completes publication safely.
        """

        with self._lock(f"publish-compaction:{owner_token}"):
            metadata = self._read_metadata()
            job = metadata["jobs"].get(str(owner_token))
            if job is None or job.get("kind") != "compaction" or job.get("status") not in {"running", "publishing"}:
                raise ProcessingError("compaction token is not active")
            if len(row_mapping) != self.record_count:
                raise ProcessingError("compaction row mapping length does not match input")
            job["status"] = "publishing"
            self._write_metadata(metadata)

            state = self._open_state()
            success_indices = np.flatnonzero(state["status"] == STATUS_SUCCESS)
            mapped_rows = np.asarray(row_mapping[success_indices], dtype="uint64")
            missing_count = int(np.count_nonzero(mapped_rows == np.iinfo("uint64").max))
            if missing_count:
                raise ProcessingError(f"compaction mapping is missing {missing_count} successful sequences")
            for start in range(0, len(success_indices), 100_000):
                indices = success_indices[start : start + 100_000]
                state["shard"][indices] = owner_token
                state["row"][indices] = row_mapping[indices]
            self._sync_state(state)

            metadata = self._read_metadata()
            job = metadata["jobs"][str(owner_token)]
            for token, previous in metadata["jobs"].items():
                if token != str(owner_token) and previous.get("shard_path"):
                    previous["shard_active"] = False
            job["shard_active"] = True
            job["status"] = "finished"
            job["finished_at"] = time.time()
            job["published_at"] = time.time()
            self._write_metadata(metadata)
            return len(success_indices)

    def abort_staging_compaction(self, owner_token: int) -> None:
        """Abandon pre-publication staging; published transactions must resume."""

        with self._lock(f"abort-compaction:{owner_token}"):
            metadata = self._read_metadata()
            job = metadata["jobs"].get(str(owner_token))
            if job is None or job.get("kind") != "compaction" or job.get("status") != "running":
                raise ProcessingError("only an unpublished staging compaction can be abandoned")
            job["status"] = "failed"
            job["shard_active"] = False
            job["finished_at"] = time.time()
            self._write_metadata(metadata)

    def set_compaction_paths(self, owner_token: int, *, shard_path: str | Path, mapping_path: str | Path) -> None:
        """Set destination paths before a compaction starts writing rows."""

        with self._lock(f"set-compaction-paths:{owner_token}"):
            metadata = self._read_metadata()
            job = metadata["jobs"].get(str(owner_token))
            if job is None or job.get("kind") != "compaction" or job.get("status") != "running":
                raise ProcessingError("compaction paths can only be changed while staging")
            job["shard_path"] = str(shard_path)
            job["mapping_path"] = str(mapping_path)
            self._write_metadata(metadata)

    def job(self, owner_token: int) -> dict:
        """Return a copy of one registered job's metadata."""

        with self._lock(f"job:{owner_token}"):
            metadata = self._read_metadata()
            try:
                return dict(metadata["jobs"][str(owner_token)])
            except KeyError as exc:
                raise ProcessingError(f"unknown owner token {owner_token}") from exc

    def running_jobs(self) -> dict[int, dict]:
        """Return copies of running owner records for scheduler reconciliation."""

        with self._lock("running-jobs"):
            metadata = self._read_metadata()
            return {
                int(token): dict(job)
                for token, job in metadata["jobs"].items()
                if job.get("status") == "running"
            }

    def set_job_shard_path(self, owner_token: int, shard_path: str | Path) -> None:
        """Record the unique shard path selected for a registered job."""

        with self._lock(f"set-shard:{owner_token}"):
            metadata = self._read_metadata()
            job = self._require_running_job(metadata, owner_token)
            job["shard_path"] = str(shard_path)
            self._write_metadata(metadata)

    def pending_ranges(self, *, statuses: tuple[str, ...] = ("pending", "claimed")) -> tuple[tuple[int, int], ...]:
        """Return half-open contiguous input-index ranges for selected states."""

        selected = {name for name in statuses}
        unknown = selected - set(_STATUS_NAMES.values())
        if unknown:
            raise ValueError(f"unknown ledger statuses: {sorted(unknown)}")
        codes = np.asarray([code for code, name in _STATUS_NAMES.items() if name in selected], dtype="uint8")
        with self._lock("ranges"):
            state = self._open_state(mode="r")
            indices = np.flatnonzero(np.isin(state["status"], codes))
        if not len(indices):
            return ()
        ranges: list[tuple[int, int]] = []
        start = previous = int(indices[0])
        for raw_index in indices[1:]:
            index = int(raw_index)
            if index != previous + 1:
                ranges.append((start, previous + 1))
                start = index
            previous = index
        ranges.append((start, previous + 1))
        return tuple(ranges)

    def successful_locations(self) -> tuple[tuple[int, int, int], ...]:
        """Return ``(input_index, shard_token, shard_row)`` for successes."""

        with self._lock("success-locations"):
            state = self._open_state(mode="r")
            indices = np.flatnonzero(state["status"] == STATUS_SUCCESS)
            return tuple(
                (int(index), int(state[index]["shard"]), int(state[index]["row"]))
                for index in indices
            )

    def successful_locations_for_shards(self, shard_tokens: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
        """Return successful locations belonging to selected shard tokens."""

        selected = tuple(int(token) for token in shard_tokens)
        if not selected:
            return ()
        with self._lock("success-locations-by-shard"):
            state = self._open_state(mode="r")
            mask = (state["status"] == STATUS_SUCCESS) & np.isin(
                state["shard"], np.asarray(selected, dtype="uint32")
            )
            indices = np.flatnonzero(mask)
            return tuple(
                (int(index), int(state[index]["shard"]), int(state[index]["row"]))
                for index in indices
            )

    def successful_shard_tokens(self) -> tuple[int, ...]:
        """Return distinct shard tokens referenced by successful ledger rows."""

        with self._lock("success-shard-tokens"):
            state = self._open_state(mode="r")
            tokens = np.unique(state["shard"][state["status"] == STATUS_SUCCESS])
            return tuple(int(token) for token in tokens)

    def statuses(self, indices: Sequence[int]) -> dict[int, dict[str, int | str]]:
        """Read states for selected input rows under one coordinator lock."""

        selected = tuple(dict.fromkeys(int(index) for index in indices))
        if any(not 0 <= index < self.record_count for index in selected):
            raise IndexError("ledger status index is out of range")
        with self._lock("statuses"):
            state = self._open_state(mode="r")
            return {
                index: {
                    "status": _STATUS_NAMES[int(state[index]["status"])],
                    "owner_token": int(state[index]["owner"]),
                    "shard_token": int(state[index]["shard"]),
                    "shard_row": int(state[index]["row"]),
                }
                for index in selected
            }

    def iter_successful_locations(self, *, scan_rows: int = 100_000) -> Iterator[tuple[int, int, int]]:
        """Yield successful locations in bounded-memory input order."""

        if scan_rows < 1:
            raise ValueError("scan_rows must be positive")
        for start in range(0, self.record_count, scan_rows):
            with self._lock(f"iterate-success-locations:{start}"):
                state = self._open_state(mode="r")
                end = min(self.record_count, start + scan_rows)
                indices = np.flatnonzero(state["status"][start:end] == STATUS_SUCCESS) + start
                batch = tuple(
                    (int(index), int(state[index]["shard"]), int(state[index]["row"]))
                    for index in indices
                )
            for location in batch:
                yield location

    def failure_events(self) -> tuple[dict, ...]:
        """Return recorded per-attempt failure events in append order."""

        with self._lock("failure-events"):
            if not self.error_path.exists():
                return ()
            with self.error_path.open(encoding="utf-8") as handle:
                return tuple(json.loads(line) for line in handle if line.strip())

    def claim(self, owner_token: int, batch_size: int) -> tuple[int, ...]:
        """Atomically claim up to ``batch_size`` pending input indices."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._lock(f"claim:{owner_token}"):
            metadata = self._read_metadata()
            self._require_running_job(metadata, owner_token)
            if any(job.get("audit_status") == "pending" for job in metadata["jobs"].values()):
                raise PendingShardAudit("a finished shard needs reconciliation before new sequences can be claimed")
            state = self._open_state()
            claimed: list[int] = []
            retry_cursor = int(metadata["retry_cursor"])
            with self.retry_path.open("rb") as handle:
                handle.seek(retry_cursor * 8)
                while len(claimed) < batch_size:
                    raw = handle.read(8)
                    if len(raw) != 8:
                        break
                    index = int(np.frombuffer(raw, dtype="<u8")[0])
                    retry_cursor += 1
                    if index < self.record_count and state[index]["status"] == STATUS_PENDING:
                        self._claim_row(state, index, owner_token, claimed)
            metadata["retry_cursor"] = retry_cursor

            next_index = int(metadata["next_index"])
            while next_index < self.record_count and len(claimed) < batch_size:
                index = next_index
                next_index += 1
                if state[index]["status"] == STATUS_PENDING:
                    self._claim_row(state, index, owner_token, claimed)
            metadata["next_index"] = next_index
            self._sync_state(state)
            self._write_metadata(metadata)
            return tuple(claimed)

    def _claim_row(self, state, index: int, owner_token: int, claimed: list[int]) -> None:
        state[index]["status"] = STATUS_CLAIMED
        state[index]["owner"] = owner_token
        state[index]["attempts"] = int(state[index]["attempts"]) + 1
        claimed.append(index)

    def complete(self, owner_token: int, index: int, *, shard_token: int, shard_row: int) -> None:
        """Check in a successful output after its shard row has committed."""

        self.complete_many(owner_token, ((index, shard_token, shard_row),))

    def complete_many(self, owner_token: int, locations: Sequence[tuple[int, int, int]]) -> None:
        """Check in a batch of committed shard rows with one state fsync."""

        locations = tuple((int(index), int(shard_token), int(shard_row)) for index, shard_token, shard_row in locations)
        if not locations:
            return
        if any(shard_row < 0 for _, _, shard_row in locations):
            raise ValueError("shard rows must be non-negative")
        indices = [index for index, _, _ in locations]
        if len(set(indices)) != len(indices):
            raise ValueError("completion batch contains duplicate input indices")
        with self._lock(f"complete-batch:{owner_token}"):
            state = self._open_state()
            for index in indices:
                self._require_claim_owner(state, owner_token, index)
            for index, shard_token, shard_row in locations:
                state[index]["status"] = STATUS_SUCCESS
                state[index]["owner"] = 0
                state[index]["shard"] = shard_token
                state[index]["row"] = shard_row
                state[index]["error_offset"] = 0
            self._sync_state(state)

    def reconcile_success(self, index: int, *, shard_token: int, shard_row: int) -> bool:
        """Adopt a verified orphan row when its producing job is no longer live."""

        with self._lock(f"reconcile:{index}"):
            metadata = self._read_metadata()
            job = metadata["jobs"].get(str(shard_token))
            if job is None or job["status"] == "running":
                return False
            state = self._open_state()
            if not 0 <= index < self.record_count:
                raise IndexError(index)
            current_status = int(state[index]["status"])
            current_owner = int(state[index]["owner"])
            if current_status == STATUS_SUCCESS:
                return int(state[index]["shard"]) == shard_token and int(state[index]["row"]) == shard_row
            if current_status == STATUS_CLAIMED and current_owner != shard_token:
                return False
            state[index]["status"] = STATUS_SUCCESS
            state[index]["owner"] = 0
            state[index]["shard"] = shard_token
            state[index]["row"] = shard_row
            self._sync_state(state)
            return True

    def fail(
        self,
        owner_token: int,
        index: int,
        *,
        error_type: str,
        error_message: str,
        max_attempts: int,
    ) -> bool:
        """Record one sequence failure; return true when it is retryable."""

        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        with self._lock(f"failure:{owner_token}:{index}"):
            state = self._open_state()
            self._require_claim_owner(state, owner_token, index)
            error_offset = self.error_path.stat().st_size
            event = {
                "index": index,
                "owner_token": owner_token,
                "attempt": int(state[index]["attempts"]),
                "error_type": error_type,
                "error_message": error_message,
                "created_at": time.time(),
            }
            _append_jsonl(self.error_path, event)
            retryable = int(state[index]["attempts"]) < max_attempts
            if retryable:
                self._append_retry_indices((index,))
                state[index]["status"] = STATUS_PENDING
            else:
                state[index]["status"] = STATUS_FAILURE
            state[index]["owner"] = 0
            state[index]["error_offset"] = error_offset
            self._sync_state(state)
            return retryable

    def release_claims(self, owner_token: int) -> int:
        """Return all uncompleted claims from this job to the retry queue."""

        with self._lock(f"release:{owner_token}"):
            state = self._open_state()
            indices = np.flatnonzero((state["status"] == STATUS_CLAIMED) & (state["owner"] == owner_token))
            indices_tuple = tuple(int(index) for index in indices)
            if indices_tuple:
                self._append_retry_indices(indices_tuple)
                state["status"][indices] = STATUS_PENDING
                state["owner"][indices] = 0
                self._sync_state(state)
            return len(indices_tuple)

    def finish_job(
        self,
        owner_token: int,
        *,
        release_claims: bool = True,
        audit_required: bool = False,
    ) -> int:
        """Mark a job finished and optionally release its in-flight claims."""

        with self._lock(f"finish:{owner_token}"):
            metadata = self._read_metadata()
            job = self._require_running_job(metadata, owner_token)
            state = self._open_state()
            indices = np.flatnonzero((state["status"] == STATUS_CLAIMED) & (state["owner"] == owner_token))
            if len(indices) and not release_claims:
                raise ProcessingError("job cannot finish while it still owns sequence claims")
            if len(indices):
                self._append_retry_indices(tuple(int(index) for index in indices))
                state["status"][indices] = STATUS_PENDING
                state["owner"][indices] = 0
                self._sync_state(state)
            job["status"] = "finished"
            job["finished_at"] = time.time()
            job["audit_status"] = "pending" if audit_required and job.get("shard_path") else "not_required"
            self._write_metadata(metadata)
            return len(indices)

    def pending_job_audits(self) -> tuple[int, ...]:
        """Return terminal prediction jobs whose shards still need reconciliation."""

        with self._lock("pending-job-audits"):
            metadata = self._read_metadata()
            return tuple(
                int(token)
                for token, job in metadata["jobs"].items()
                if job.get("audit_status") == "pending" and job.get("status") != "running"
            )

    def mark_job_audits_complete(self, owner_tokens: Sequence[int]) -> None:
        """Mark reconciled terminal job shards so later jobs need not rescan them."""

        tokens = tuple(dict.fromkeys(int(token) for token in owner_tokens))
        if not tokens:
            return
        with self._lock("complete-job-audits"):
            metadata = self._read_metadata()
            for token in tokens:
                job = metadata["jobs"].get(str(token))
                if job is None or job.get("status") == "running":
                    raise ProcessingError(f"cannot complete shard audit for active or unknown job {token}")
                if job.get("audit_status") == "pending":
                    job["audit_status"] = "complete"
                    job["audited_at"] = time.time()
            self._write_metadata(metadata)

    def reclaim_expired(self, *, now: float | None = None, grace_seconds: float = 300.0) -> int:
        """Return claims whose registered job deadline plus grace has passed."""

        if grace_seconds < 0:
            raise ValueError("grace_seconds must be non-negative")
        now = time.time() if now is None else now
        with self._lock("reclaim-expired"):
            metadata = self._read_metadata()
            expired = {
                int(token)
                for token, job in metadata["jobs"].items()
                if job["status"] == "running" and float(job["deadline_epoch"]) + grace_seconds <= now
            }
            if not expired:
                return 0
            state = self._open_state()
            owner_matches = np.isin(state["owner"], np.asarray(tuple(expired), dtype="uint32"))
            indices = np.flatnonzero((state["status"] == STATUS_CLAIMED) & owner_matches)
            if len(indices):
                self._append_retry_indices(tuple(int(index) for index in indices))
                state["status"][indices] = STATUS_PENDING
                state["owner"][indices] = 0
                self._sync_state(state)
            for token in expired:
                job = metadata["jobs"][str(token)]
                job["status"] = "expired"
                job["expired_at"] = now
                if job.get("shard_path"):
                    job["audit_status"] = "pending"
            self._write_metadata(metadata)
            return len(indices)

    def reclaim_scheduler_finished(self, terminal_states: Mapping[int, str]) -> int:
        """Reclaim claims only for owners confirmed terminal by Slurm accounting."""

        if not terminal_states:
            return 0
        with self._lock("reclaim-scheduler-finished"):
            metadata = self._read_metadata()
            eligible = {
                int(token): str(state_name)
                for token, state_name in terminal_states.items()
                if str(token) in metadata["jobs"] and metadata["jobs"][str(token)].get("status") == "running"
            }
            if not eligible:
                return 0
            state = self._open_state()
            owner_matches = np.isin(state["owner"], np.asarray(tuple(eligible), dtype="uint32"))
            indices = np.flatnonzero((state["status"] == STATUS_CLAIMED) & owner_matches)
            if len(indices):
                self._append_retry_indices(tuple(int(index) for index in indices))
                state["status"][indices] = STATUS_PENDING
                state["owner"][indices] = 0
                self._sync_state(state)
            now = time.time()
            for token, scheduler_state in eligible.items():
                job = metadata["jobs"][str(token)]
                job["status"] = "scheduler_finished"
                job["scheduler_state"] = scheduler_state
                job["reclaimed_at"] = now
                if job.get("shard_path"):
                    job["audit_status"] = "pending"
            self._write_metadata(metadata)
            return len(indices)

    def retry_failed(self) -> int:
        """Explicitly requeue all terminal failures, beginning a new attempt cycle."""

        with self._lock("retry-failed"):
            metadata = self._read_metadata()
            if any(
                job.get("kind") == "compaction" and job.get("status") in {"running", "publishing"}
                for job in metadata["jobs"].values()
            ):
                raise ProcessingError("terminal failures cannot be retried during shard compaction")
            if any(job.get("audit_status") == "pending" for job in metadata["jobs"].values()):
                raise PendingShardAudit("terminal failures cannot be retried before shard reconciliation")
            state = self._open_state()
            indices = np.flatnonzero(state["status"] == STATUS_FAILURE)
            if len(indices):
                self._append_retry_indices(tuple(int(index) for index in indices))
                state["status"][indices] = STATUS_PENDING
                state["attempts"][indices] = 0
                self._sync_state(state)
            return len(indices)

    def status(self, index: int) -> dict[str, int | str]:
        """Read one sequence's ledger state and committed output location."""

        with self._lock(f"status:{index}"):
            state = self._open_state(mode="r")
            if not 0 <= index < self.record_count:
                raise IndexError(index)
            row = state[index]
            return {
                "status": _STATUS_NAMES[int(row["status"])],
                "attempts": int(row["attempts"]),
                "owner_token": int(row["owner"]),
                "shard_token": int(row["shard"]),
                "shard_row": int(row["row"]),
                "error_offset": int(row["error_offset"]),
            }

    def counts(self) -> dict[str, int]:
        """Return counts by ledger status."""

        with self._lock("counts"):
            state = self._open_state(mode="r")
            values, counts = np.unique(state["status"], return_counts=True)
            result = {name: 0 for name in _STATUS_NAMES.values()}
            result.update({_STATUS_NAMES[int(value)]: int(count) for value, count in zip(values, counts)})
            return result

    def _append_retry_indices(self, indices: Sequence[int]) -> None:
        if not indices:
            return
        with self.retry_path.open("ab") as handle:
            handle.write(np.asarray(indices, dtype="<u8").tobytes())
            handle.flush()
            os.fsync(handle.fileno())

    def _open_state(self, *, mode: str = "r+"):
        return np.memmap(self.state_path, dtype=_ROW_DTYPE, mode=mode, shape=(self.record_count,))

    def _sync_state(self, state) -> None:
        state.flush()
        _fsync_file(self.state_path)
        del state

    def _read_metadata(self) -> dict:
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _write_metadata(self, metadata: dict) -> None:
        temporary = self.root / f".ledger-{os.getpid()}-{uuid.uuid4().hex}.tmp"
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.metadata_path)
        descriptor = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _require_running_job(self, metadata: dict, owner_token: int) -> dict:
        job = metadata["jobs"].get(str(owner_token))
        if job is None or job["status"] != "running":
            raise ProcessingError(f"owner token {owner_token} is not registered as a running job")
        return job

    def _require_claim_owner(self, state, owner_token: int, index: int) -> None:
        if not 0 <= index < self.record_count:
            raise IndexError(index)
        if int(state[index]["status"]) != STATUS_CLAIMED or int(state[index]["owner"]) != owner_token:
            raise ProcessingError(f"owner token {owner_token} does not hold sequence index {index}")


def _fingerprint(records: Sequence[SequenceRecord]) -> str:
    digest = hashlib.sha256()
    seen: set[str] = set()
    for record in records:
        if record.sequence_id in seen:
            raise ValueError(f"duplicate sequence ID in prediction input: {record.sequence_id}")
        seen.add(record.sequence_id)
        digest.update(record.sequence_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(record.sequence.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _append_jsonl(path: Path, payload: dict) -> None:
    line = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
