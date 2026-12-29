"""Single-node, deadline-aware ESMFold prediction job orchestration."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
from typing import Iterator, Sequence, overload
import uuid

import numpy as np

from .errors import ProcessingError
from .models import PredictionStatus, SequenceRecord, StructureRecord
from .prediction import ESMFoldPredictor, ESMFoldSettings, GPUWorkerPool
from .prediction_ledger import FilesystemPredictionLedger, PendingShardAudit
from .sequence_io import read_fasta, read_tsv
from .storage import ZarrStructureShard


@dataclass(frozen=True, slots=True)
class ESMFoldFactory:
    """Pickleable worker factory for spawned GPU processes."""

    settings: ESMFoldSettings

    def __call__(self, device: str) -> ESMFoldPredictor:
        return ESMFoldPredictor.from_pretrained(self.settings, device=device)


class _ParquetSequenceInput(Sequence[SequenceRecord]):
    """Random-access Parquet input with a bounded Arrow-batch cache."""

    def __init__(
        self,
        path: str | Path,
        *,
        cached_row_groups: int = 2,
        batch_size: int = 8192,
    ) -> None:
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise RuntimeError("parquet input requires pyarrow") from exc
        if cached_row_groups < 1:
            raise ValueError("cached_row_groups must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.path = Path(path)
        self._file = parquet.ParquetFile(self.path)
        self._row_group_starts: list[int] = []
        count = 0
        for row_group in range(self._file.metadata.num_row_groups):
            self._row_group_starts.append(count)
            count += self._file.metadata.row_group(row_group).num_rows
        self._length = count
        self._cached_row_groups = cached_row_groups
        self._batch_size = batch_size
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> SequenceRecord: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[SequenceRecord, ...]: ...

    def __getitem__(self, index: int | slice) -> SequenceRecord | tuple[SequenceRecord, ...]:
        if isinstance(index, slice):
            return tuple(self[position] for position in range(*index.indices(self._length)))
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        row_group = bisect_right(self._row_group_starts, index) - 1
        if row_group not in self._cache:
            self._cache[row_group] = self._new_cursor(row_group)
            while len(self._cache) > self._cached_row_groups:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(row_group)
        cursor = self._cache[row_group]
        local_index = index - self._row_group_starts[row_group]
        if cursor["ids"] and local_index < cursor["start"]:
            cursor = self._new_cursor(row_group)
            self._cache[row_group] = cursor
        while not cursor["ids"] or local_index >= cursor["start"] + len(cursor["ids"]):
            cursor["start"] += len(cursor["ids"])
            batch = next(cursor["iterator"], None)
            if batch is None:
                raise IndexError(index)
            cursor["ids"] = batch.column("sequence_id").to_pylist()
            cursor["sequences"] = batch.column("sequence").to_pylist()
        offset = local_index - cursor["start"]
        return SequenceRecord(cursor["ids"][offset], cursor["sequences"][offset])

    def _new_cursor(self, row_group: int) -> dict:
        return {
            "iterator": iter(
                self._file.iter_batches(
                    batch_size=self._batch_size,
                    row_groups=[row_group],
                    columns=["sequence_id", "sequence"],
                )
            ),
            "start": 0,
            "ids": [],
            "sequences": [],
        }


def read_sequence_input(path: str | Path) -> Sequence[SequenceRecord]:
    """Read supported inputs in stable source order.

    Parquet uses a bounded Arrow-batch cache so a large sequence collection
    does not become millions of Python objects in every prediction job.
    """

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".fa", ".fasta", ".faa"}:
        return tuple(read_fasta(path))
    if suffix in {".tsv", ".txt"}:
        return tuple(read_tsv(path))
    if suffix in {".parquet", ".pq"}:
        return _ParquetSequenceInput(path)
    raise ValueError(f"unsupported sequence input extension: {suffix}")


def iter_sequence_input(path: str | Path) -> Iterator[SequenceRecord]:
    """Stream records in stable order without retaining a whole input file."""

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".fa", ".fasta", ".faa"}:
        yield from read_fasta(path)
        return
    if suffix in {".tsv", ".txt"}:
        yield from read_tsv(path)
        return
    if suffix in {".parquet", ".pq"}:
        records = _ParquetSequenceInput(path)
        for index in range(len(records)):
            yield records[index]
        return
    raise ValueError(f"unsupported sequence input extension: {suffix}")


def run_esmfold_job(
    records: Sequence[SequenceRecord],
    *,
    run_root: str | Path,
    job_id: str,
    deadline_epoch: float,
    settings: ESMFoldSettings,
    devices: tuple[str, ...],
    max_tokens: int = 1024,
    claim_batch_size: int = 128,
    time_reserve_seconds: float = 300,
    sequences_per_second_estimate: float = 1.0,
    max_attempts: int = 2,
    error_burst_count: int = 8,
    error_burst_window_seconds: float = 300,
    claim_grace_seconds: float = 300,
    lock_timeout: float = 60,
    predictor_factory=None,
) -> dict:
    """Claim, predict, and persist work until the shared backlog is exhausted.

    The scheduler end time is treated as a hard stop for new work. Output is
    committed to a job-owned Zarr shard before the ledger marks success.
    """

    if not records:
        raise ValueError("sequence input is empty")
    if deadline_epoch <= time.time() or time_reserve_seconds < 0:
        raise ValueError("deadline must be in the future and reserve non-negative")
    if claim_batch_size < 1 or sequences_per_second_estimate <= 0:
        raise ValueError("claim batch size and throughput estimate must be positive")
    root = Path(run_root)
    ledger = FilesystemPredictionLedger(root / "ledger", records, lock_timeout=lock_timeout)
    reclaimed = ledger.reclaim_expired(grace_seconds=claim_grace_seconds)
    scheduler_terminal = _slurm_terminal_jobs(ledger.running_jobs())
    reclaimed += ledger.reclaim_scheduler_finished(scheduler_terminal)
    pending_audits = ledger.pending_job_audits()
    if pending_audits:
        startup_audit = audit_prediction_run(
            records,
            run_root=root,
            repair=True,
            shard_tokens=pending_audits,
            ledger_instance=ledger,
            timeout_seconds=_startup_audit_budget_seconds(deadline_epoch, time_reserve_seconds),
        )
        if not startup_audit["ok"]:
            raise ProcessingError(
                "startup shard reconciliation found unresolved output mismatches; "
                "no new sequences were claimed"
            )
        ledger.mark_job_audits_complete(pending_audits)
    shard_dir = root / "structures"
    shard_dir.mkdir(parents=True, exist_ok=True)
    safe_job_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in job_id)
    provisional_shard = shard_dir / f"job-{safe_job_id}.zarr"
    owner = ledger.register_job(job_id, deadline_epoch=deadline_epoch, shard_path=str(provisional_shard))
    shard_path = shard_dir / f"job-{safe_job_id}-{owner:08d}.zarr"
    # The token-suffixed path prevents collisions when a debug job ID is reused.
    ledger.set_job_shard_path(owner, shard_path)

    started = time.time()
    recent_failures: list[float] = []
    attempts = completed = failed = 0
    stop_reason = "backlog_exhausted"
    try:
        with ZarrStructureShard(shard_path, mode="a") as as_shard:
            factory = predictor_factory if predictor_factory is not None else ESMFoldFactory(settings)
            with GPUWorkerPool(devices, factory, max_tokens=max_tokens, model_settings=settings.as_dict()) as pool:
                while True:
                    remaining = deadline_epoch - time.time() - time_reserve_seconds
                    if remaining <= 0:
                        stop_reason = "time_reserve_reached"
                        break
                    throughput_bound = max(1, int(remaining * sequences_per_second_estimate))
                    claim_limit = min(claim_batch_size, throughput_bound)
                    try:
                        indices = ledger.claim(owner, claim_limit)
                    except PendingShardAudit:
                        if deadline_epoch - time.time() - time_reserve_seconds <= 0:
                            stop_reason = "pending_shard_reconciliation"
                            break
                        time.sleep(0.25)
                        continue
                    if not indices:
                        break
                    batch_records = tuple(records[index] for index in indices)
                    try:
                        entries, structures = pool.predict_with_structures(
                            batch_records, timeout_seconds=remaining
                        )
                    except TimeoutError:
                        stop_reason = "prediction_time_limit"
                        break
                    attempts += len(entries)
                    successful_pairs = [
                        (index, entry, structures.get(entry.record_id))
                        for index, entry in zip(indices, entries)
                        if entry.status is PredictionStatus.SUCCESS
                    ]
                    if any(structure is None for _, _, structure in successful_pairs):
                        missing_id = next(entry.record_id for _, entry, structure in successful_pairs if structure is None)
                        raise ProcessingError(f"worker omitted successful structure {missing_id}")
                    committed_rows = as_shard.append_many(
                        structure for _, _, structure in successful_pairs if structure is not None
                    )
                    row_by_index = {
                        index: row for (index, _, _), row in zip(successful_pairs, committed_rows)
                    }
                    ledger.complete_many(
                        owner,
                        tuple((index, owner, row_by_index[index]) for index, _, _ in successful_pairs),
                    )
                    completed += len(successful_pairs)
                    for index, entry in zip(indices, entries):
                        if entry.status is PredictionStatus.SUCCESS:
                            continue
                        else:
                            if entry.error_type in {"OSError", "MemoryError", "RuntimeError"}:
                                raise ProcessingError(
                                    f"infrastructure or unrecoverable model error for {entry.record_id}: "
                                    f"{entry.error_type}: {entry.error_message}"
                                )
                            now = time.time()
                            recent_failures = [timestamp for timestamp in recent_failures if now - timestamp <= error_burst_window_seconds]
                            recent_failures.append(now)
                            ledger.fail(
                                owner,
                                index,
                                error_type=entry.error_type or "PredictionFailure",
                                error_message=entry.error_message or "prediction failed",
                                max_attempts=max_attempts,
                            )
                            failed += 1
                            if len(recent_failures) >= error_burst_count:
                                raise ProcessingError("prediction error burst exceeded configured threshold")
    except BaseException as exc:
        try:
            released = ledger.finish_job(owner, release_claims=True, audit_required=True)
        except Exception as finish_error:
            released = None
            finish_message = str(finish_error)
        else:
            finish_message = None
        try:
            failure_audit = audit_prediction_run(
                records,
                run_root=root,
                repair=True,
                shard_tokens=(owner,),
                ledger_instance=ledger,
                timeout_seconds=_audit_budget_seconds(deadline_epoch, time_reserve_seconds),
            )
            if failure_audit.get("ok"):
                ledger.mark_job_audits_complete((owner,))
        except Exception as audit_error:
            failure_audit = {
                "ok": False,
                "error_type": type(audit_error).__name__,
                "error_message": str(audit_error),
            }
        failed_report = {
            "schema_version": 1,
            "job_id": job_id,
            "owner_token": owner,
            "input_count": len(records),
            "input_fingerprint": ledger.input_fingerprint,
            "started_at": started,
            "finished_at": time.time(),
            "elapsed_seconds": time.time() - started,
            "deadline_epoch": deadline_epoch,
            "stop_reason": "job_error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "attempted_this_job": attempts,
            "completed_this_job": completed,
            "failed_attempts_this_job": failed,
            "released_claims": released,
            "finish_error": finish_message,
            "reclaimed_expired_claims": reclaimed,
            "ledger_counts": ledger.counts(),
            "pending_index_ranges": ledger.pending_ranges(),
            "failed_index_ranges": ledger.pending_ranges(statuses=("failure",)),
            "shard_path": str(shard_path),
            "model_settings": settings.as_dict(),
            "job_shard_audit": failure_audit,
        }
        try:
            _write_job_report(root, safe_job_id, owner, failed_report)
        except Exception:
            pass
        raise
    released = ledger.finish_job(owner, release_claims=True, audit_required=True)
    try:
        job_audit = audit_prediction_run(
            records,
            run_root=root,
            repair=True,
            shard_tokens=(owner,),
            ledger_instance=ledger,
            timeout_seconds=_audit_budget_seconds(deadline_epoch, time_reserve_seconds),
        )
        if job_audit.get("ok"):
            ledger.mark_job_audits_complete((owner,))
    except Exception as audit_error:
        job_audit = {"ok": False, "error_type": type(audit_error).__name__, "error_message": str(audit_error)}
    finished = time.time()
    report = {
        "schema_version": 1,
        "job_id": job_id,
        "owner_token": owner,
        "input_count": len(records),
        "input_fingerprint": ledger.input_fingerprint,
        "started_at": started,
        "finished_at": finished,
        "elapsed_seconds": finished - started,
        "deadline_epoch": deadline_epoch,
        "stop_reason": stop_reason,
        "attempted_this_job": attempts,
        "completed_this_job": completed,
        "failed_attempts_this_job": failed,
        "released_claims": released,
        "reclaimed_expired_claims": reclaimed,
        "ledger_counts": ledger.counts(),
        "pending_index_ranges": ledger.pending_ranges(),
        "failed_index_ranges": ledger.pending_ranges(statuses=("failure",)),
        "shard_path": str(shard_path),
        "model_settings": settings.as_dict(),
        "job_shard_audit": job_audit,
    }
    report_path = _write_job_report(root, safe_job_id, owner, report)
    report["report_path"] = str(report_path)
    return report


def _audit_budget_seconds(
    deadline_epoch: float,
    time_reserve_seconds: float,
    *,
    now: float | None = None,
) -> float:
    """Bound shutdown audit time while preserving a report/cleanup margin."""

    report_reserve = min(60.0, max(5.0, time_reserve_seconds * 0.2))
    remaining = deadline_epoch - (time.time() if now is None else now)
    return max(0.0, remaining - report_reserve)


def _startup_audit_budget_seconds(
    deadline_epoch: float,
    time_reserve_seconds: float,
    *,
    now: float | None = None,
) -> float:
    """Bound preflight reconciliation without spending the prediction reserve."""

    remaining = deadline_epoch - (time.time() if now is None else now)
    return max(0.0, remaining - time_reserve_seconds)


def _write_job_report(root: Path, safe_job_id: str, owner: int, report: dict) -> Path:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / f"job-{safe_job_id}-{owner:08d}.json"
    _write_json_atomic(report_path, report)
    return report_path


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


_SLURM_TERMINAL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "SPECIAL_EXIT",
    "TIMEOUT",
}


def _slurm_terminal_jobs(running_jobs: dict[int, dict]) -> dict[int, str]:
    """Return only scheduler-confirmed terminal jobs; unknown jobs stay leased."""

    wanted = {
        token: str(job.get("job_id", ""))
        for token, job in running_jobs.items()
        if str(job.get("job_id", "")).isdigit()
    }
    if not wanted:
        return {}
    active_ids: set[str] = set()
    try:
        queue_result = subprocess.run(
            ["squeue", "--noheader", "--format=%i|%T"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if queue_result.returncode == 0:
            for line in queue_result.stdout.splitlines():
                fields = line.strip().split("|", 1)
                if len(fields) == 2:
                    active_ids.add(fields[0].split(".", 1)[0])
    except (OSError, subprocess.TimeoutExpired):
        pass

    candidates = {token: job_id for token, job_id in wanted.items() if job_id not in active_ids}
    if not candidates:
        return {}
    try:
        accounting_result = subprocess.run(
            [
                "sacct",
                "--noheader",
                "--parsable2",
                f"--jobs={','.join(sorted(set(candidates.values())))}",
                "--format=JobIDRaw,State",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if accounting_result.returncode != 0:
        return {}
    accounting: dict[str, tuple[bool, str]] = {}
    for line in accounting_result.stdout.splitlines():
        fields = line.strip().split("|", 1)
        if len(fields) != 2:
            continue
        raw_id, raw_state = fields
        base_id = raw_id.split(".", 1)[0]
        state_name = raw_state.split()[0].split("+", 1)[0].upper()
        if state_name in _SLURM_TERMINAL_STATES:
            exact = raw_id == base_id
            if base_id not in accounting or exact or not accounting[base_id][0]:
                accounting[base_id] = (exact, state_name)
    return {
        token: accounting[job_id][1]
        for token, job_id in candidates.items()
        if job_id in accounting
    }


def audit_prediction_run(
    records: Sequence[SequenceRecord],
    *,
    run_root: str | Path,
    repair: bool = False,
    shard_tokens: Sequence[int] | None = None,
    ledger_instance: FilesystemPredictionLedger | None = None,
    timeout_seconds: float | None = None,
) -> dict:
    """Compare ledger successes with shards; optionally adopt verified orphan rows."""

    root = Path(run_root)
    ledger = ledger_instance or FilesystemPredictionLedger(root / "ledger", records)
    selected_tokens = None if shard_tokens is None else {int(token) for token in shard_tokens}
    metadata = ledger._read_metadata()
    shard_paths = {
        int(token): job.get("shard_path")
        for token, job in metadata["jobs"].items()
        if job.get("shard_path")
        and job.get("shard_active", True)
        and (selected_tokens is None or int(token) in selected_tokens)
    }
    if selected_tokens is not None:
        return _audit_selected_shards(
            records,
            ledger,
            selected_tokens,
            shard_paths,
            repair=repair,
            timeout_seconds=timeout_seconds,
        )
    return _audit_all_shards(records, ledger, shard_paths, repair=repair)


def _audit_all_shards(
    records: Sequence[SequenceRecord],
    ledger: FilesystemPredictionLedger,
    shard_paths: dict[int, str | None],
    *,
    repair: bool,
) -> dict:
    """Audit all active shards using bounded coordinate reads."""

    missing_rows: list[dict] = []
    mismatched_ids: list[dict] = []
    orphan_rows: list[dict] = []
    orphan_locations: dict[str, list[tuple[int, int]]] = {}
    checked = 0
    adopted = 0
    tokens = set(shard_paths) | set(ledger.successful_shard_tokens())
    for token in tokens:
        expected = ledger.successful_locations_for_shards((token,))
        shard_path = shard_paths.get(token)
        if not shard_path or not Path(shard_path).exists():
            missing_rows.extend(
                {"input_index": index, "shard_token": token, "shard_row": row}
                for index, _, row in expected
            )
            continue
        expected_rows = {row for _, _, row in expected}
        with ZarrStructureShard(shard_path, mode="r") as shard:
            row_count = sum(1 for _ in shard.iter_index_entries())
            for start in range(0, len(expected), 256):
                batch = expected[start : start + 256]
                try:
                    stored = shard.read_rows(row for _, _, row in batch)
                except (IndexError, ProcessingError) as exc:
                    missing_rows.extend(
                        {"input_index": index, "shard_token": token, "shard_row": row, "error": str(exc)}
                        for index, _, row in batch
                    )
                    checked += len(batch)
                    continue
                for index, _, row in batch:
                    checked += 1
                    structure = stored.get(row)
                    if structure is None:
                        missing_rows.append({"input_index": index, "shard_token": token, "shard_row": row})
                    elif structure.sequence_id != records[index].sequence_id:
                        mismatched_ids.append(
                            {
                                "input_index": index,
                                "expected_id": records[index].sequence_id,
                                "observed_id": structure.sequence_id,
                                "shard_token": token,
                                "shard_row": row,
                            }
                        )

            unmatched = (row for row in range(row_count) if row not in expected_rows)
            while True:
                batch_rows = []
                try:
                    for _ in range(256):
                        batch_rows.append(next(unmatched))
                except StopIteration:
                    pass
                if not batch_rows:
                    break
                try:
                    stored = shard.read_rows(batch_rows)
                except (IndexError, ProcessingError) as exc:
                    orphan_rows.extend(
                        {"shard_token": token, "shard_row": row, "error": str(exc)} for row in batch_rows
                    )
                    continue
                for row in batch_rows:
                    structure = stored.get(row)
                    if structure is None:
                        orphan_rows.append({"shard_token": token, "shard_row": row})
                    else:
                        orphan_locations.setdefault(structure.sequence_id, []).append((token, row))

    candidate_ids = set(orphan_locations)
    input_index = {
        record.sequence_id: index
        for index, record in enumerate(records)
        if record.sequence_id in candidate_ids
    }
    candidate_indices = tuple(input_index.values())
    states = ledger.statuses(candidate_indices)
    duplicates: dict[str, list[dict]] = {}
    for sequence_id, places in orphan_locations.items():
        input_record_index = input_index.get(sequence_id)
        already_successful = (
            input_record_index is not None and states[input_record_index]["status"] == "success"
        )
        if len(places) > 1 or already_successful:
            duplicates[sequence_id] = [
                {"shard_token": token, "shard_row": row} for token, row in places
            ]
        if repair and input_record_index is not None and len(places) == 1 and not already_successful:
            token, row = places[0]
            if ledger.reconcile_success(input_record_index, shard_token=token, shard_row=row):
                adopted += 1
                continue
        orphan_rows.extend(
            {"shard_token": token, "shard_row": row, "sequence_id": sequence_id}
            for token, row in places
        )

    if adopted:
        repaired = _audit_all_shards(records, ledger, shard_paths, repair=False)
        repaired["adopted_orphan_rows"] = adopted
        return repaired
    return {
        "input_count": len(records),
        "shard_tokens": sorted(tokens),
        "ledger_counts": ledger.counts(),
        "successful_locations_checked": checked,
        "adopted_orphan_rows": 0,
        "missing_rows": missing_rows,
        "mismatched_ids": mismatched_ids,
        "orphan_rows": orphan_rows,
        "duplicate_ids": duplicates,
        "claimed_index_ranges": ledger.pending_ranges(statuses=("claimed",)),
        "ok": not missing_rows and not mismatched_ids and not orphan_rows and not duplicates,
    }


def _audit_selected_shards(
    records: Sequence[SequenceRecord],
    ledger: FilesystemPredictionLedger,
    selected_tokens: set[int],
    shard_paths: dict[int, str | None],
    *,
    repair: bool,
    timeout_seconds: float | None,
) -> dict:
    """Audit job-owned rows in bounded coordinate batches and wall time."""

    audit_deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

    def check_time() -> None:
        if audit_deadline is not None and time.monotonic() >= audit_deadline:
            raise TimeoutError("job shard audit exhausted its reserved wall time")

    locations = ledger.successful_locations_for_shards(tuple(selected_tokens))
    by_shard: dict[int, list[tuple[int, int]]] = {}
    for input_index, token, row in locations:
        by_shard.setdefault(token, []).append((input_index, row))
    missing_rows: list[dict] = []
    mismatched_ids: list[dict] = []
    orphan_rows: list[dict] = []
    duplicate_ids: dict[str, list[tuple[int, int]]] = {}
    checked = 0
    adopted_count = 0

    for token in selected_tokens:
        check_time()
        shard_path = shard_paths.get(token)
        if not shard_path or not Path(shard_path).exists():
            missing_rows.extend(
                {"input_index": index, "shard_token": token, "shard_row": row}
                for index, row in by_shard.get(token, ())
            )
            continue
        expected = by_shard.get(token, [])
        expected_rows = {row for _, row in expected}
        seen_ids: dict[str, list[tuple[int, int]]] = {}
        orphan_records: list[tuple[int, StructureRecord]] = []
        with ZarrStructureShard(shard_path, mode="r") as shard:
            row_count = 0
            for _ in shard.iter_index_entries():
                row_count += 1
                if row_count % 1024 == 0:
                    check_time()

            for offset in range(0, len(expected), 256):
                check_time()
                batch = expected[offset : offset + 256]
                try:
                    stored = shard.read_rows(row for _, row in batch)
                except (IndexError, ProcessingError) as exc:
                    missing_rows.extend(
                        {"input_index": index, "shard_token": token, "shard_row": row, "error": str(exc)}
                        for index, row in batch
                    )
                    checked += len(batch)
                    continue
                for index, row in batch:
                    checked += 1
                    record = stored.get(row)
                    if record is None:
                        missing_rows.append({"input_index": index, "shard_token": token, "shard_row": row})
                    elif record.sequence_id != records[index].sequence_id:
                        mismatched_ids.append(
                            {
                                "input_index": index,
                                "expected_id": records[index].sequence_id,
                                "observed_id": record.sequence_id,
                                "shard_token": token,
                                "shard_row": row,
                            }
                        )
                    else:
                        seen_ids.setdefault(record.sequence_id, []).append((token, row))

            unmatched = (row for row in range(row_count) if row not in expected_rows)
            while True:
                check_time()
                batch_rows = []
                try:
                    for _ in range(256):
                        batch_rows.append(next(unmatched))
                except StopIteration:
                    pass
                if not batch_rows:
                    break
                try:
                    stored = shard.read_rows(batch_rows)
                except (IndexError, ProcessingError) as exc:
                    orphan_rows.extend(
                        {"shard_token": token, "shard_row": row, "error": str(exc)} for row in batch_rows
                    )
                    continue
                for row in batch_rows:
                    record = stored.get(row)
                    if record is None:
                        orphan_rows.append({"shard_token": token, "shard_row": row})
                        continue
                    orphan_records.append((row, record))
                    seen_ids.setdefault(record.sequence_id, []).append((token, row))
            duplicate_ids.update(
                {sequence_id: places for sequence_id, places in seen_ids.items() if len(places) > 1}
            )

        if orphan_records and not repair:
            orphan_rows.extend(
                {"shard_token": token, "shard_row": row, "sequence_id": record.sequence_id}
                for row, record in orphan_records
            )
        elif orphan_records and repair:
            orphan_ids = {record.sequence_id for _, record in orphan_records}
            matching_input = {
                record.sequence_id: index
                for index, record in enumerate(records)
                if record.sequence_id in orphan_ids
            }
            known_indices = {index for index, _, _ in locations}
            for row, record in orphan_records:
                check_time()
                input_record_index = matching_input.get(record.sequence_id)
                duplicate_places = seen_ids.get(record.sequence_id, ())
                if input_record_index is None or input_record_index in known_indices or len(duplicate_places) > 1:
                    orphan_rows.append(
                        {"shard_token": token, "shard_row": row, "sequence_id": record.sequence_id}
                    )
                    continue
                if ledger.reconcile_success(input_record_index, shard_token=token, shard_row=row):
                    adopted_count += 1
                else:
                    orphan_rows.append(
                        {"shard_token": token, "shard_row": row, "sequence_id": record.sequence_id}
                    )

    if adopted_count:
        remaining = None if audit_deadline is None else max(0.0, audit_deadline - time.monotonic())
        repaired = _audit_selected_shards(
            records,
            ledger,
            selected_tokens,
            shard_paths,
            repair=False,
            timeout_seconds=remaining,
        )
        repaired["adopted_orphan_rows"] = adopted_count
        return repaired
    return {
        "input_count": len(records),
        "shard_tokens": sorted(selected_tokens),
        "ledger_counts": ledger.counts(),
        "successful_locations_checked": checked,
        "adopted_orphan_rows": 0,
        "missing_rows": missing_rows,
        "mismatched_ids": mismatched_ids,
        "orphan_rows": orphan_rows,
        "duplicate_ids": duplicate_ids,
        "claimed_index_ranges": ledger.pending_ranges(statuses=("claimed",)),
        "ok": not missing_rows and not mismatched_ids and not orphan_rows and not duplicate_ids,
    }


def compact_prediction_run(
    records: Sequence[SequenceRecord], *, run_root: str | Path, discard_staging: bool = False
) -> dict:
    """Merge committed prediction rows and atomically repoint the ledger.

    Compaction requires all prediction jobs to have finished. The destination
    shard and input-index-to-row mapping are durable before ledger locations
    are changed. A transaction interrupted after publication starts can be
    resumed by calling this function again.
    """

    root = Path(run_root)
    ledger = FilesystemPredictionLedger(root / "ledger", records)
    ledger.reclaim_expired()
    maintenance = root / "maintenance"
    maintenance.mkdir(parents=True, exist_ok=True)
    metadata = ledger._read_metadata()
    compactions = [
        (int(token), job)
        for token, job in metadata["jobs"].items()
        if job.get("kind") == "compaction" and job.get("status") in {"running", "publishing"}
    ]
    if len(compactions) > 1:
        raise ProcessingError("ledger contains multiple active compaction transactions")
    if compactions:
        token, job = compactions[0]
        if job.get("status") == "running" and discard_staging:
            ledger.abort_staging_compaction(token)
            shutil.rmtree(job["shard_path"], ignore_errors=True)
            try:
                Path(job["mapping_path"]).unlink()
            except FileNotFoundError:
                pass
            compactions = []
        elif job.get("status") != "publishing":
            raise ProcessingError(
                "an interrupted staging compaction exists; after confirming it has no live writer, "
                "rerun with discard_staging=True to remove it before restarting"
            )
        else:
            mapping = np.load(job["mapping_path"], mmap_mode="r")
            compacted = ledger.publish_compaction(token, mapping)
            result = {
                "owner_token": token,
                "compacted_successes": compacted,
                "resumed_publication": True,
                "shard_path": job["shard_path"],
            }
            _write_json_atomic(maintenance / f"compaction-{token:08d}.json", result)
            return result

    shard_dir = root / "structures"
    shard_dir.mkdir(parents=True, exist_ok=True)
    placeholder = maintenance / f"compaction-staging-{os.getpid()}.zarr"
    placeholder_mapping = maintenance / f"compaction-staging-{os.getpid()}.npy"
    token = ledger.register_compaction(
        f"compaction-{int(time.time())}-{os.getpid()}",
        shard_path=placeholder,
        mapping_path=placeholder_mapping,
    )
    shard_path = shard_dir / f"compacted-{token:08d}.zarr"
    mapping_path = maintenance / f"compaction-{token:08d}-input-to-row.npy"
    ledger.set_compaction_paths(token, shard_path=shard_path, mapping_path=mapping_path)

    mapping = np.lib.format.open_memmap(mapping_path, mode="w+", dtype="<u8", shape=(len(records),))
    mapping[:] = np.iinfo("uint64").max
    mapping.flush()
    next_row = 0
    buffered_by_shard: dict[int, list[tuple[int, int]]] = {}

    def flush_source(source_token: int, target: ZarrStructureShard) -> None:
        nonlocal next_row
        pairs = buffered_by_shard.pop(source_token)
        source_job = metadata["jobs"].get(str(source_token))
        if source_job is None or not source_job.get("shard_path"):
            raise ProcessingError(f"ledger references missing source shard token {source_token}")
        with ZarrStructureShard(source_job["shard_path"], mode="r") as source:
            source_rows = source.read_rows(source_row for _, source_row in pairs)
        source_records = []
        for input_record_index, source_row in pairs:
            record = source_rows.get(source_row)
            if record is None or record.sequence_id != records[input_record_index].sequence_id:
                raise ProcessingError(f"source shard row does not match input index {input_record_index}")
            source_records.append((input_record_index, record))
        appended = target.append_many(record for _, record in source_records)
        for (input_record_index, _), target_row in zip(source_records, appended):
            mapping[input_record_index] = target_row
            next_row += 1

    try:
        with ZarrStructureShard(shard_path, mode="a") as target:
            for input_record_index, source_token, source_row in ledger.iter_successful_locations(scan_rows=100_000):
                pending = buffered_by_shard.setdefault(source_token, [])
                pending.append((input_record_index, source_row))
                if len(pending) >= 64:
                    flush_source(source_token, target)
            for source_token in tuple(buffered_by_shard):
                flush_source(source_token, target)
        mapping.flush()
        descriptor = os.open(mapping_path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        compacted = ledger.publish_compaction(token, mapping)
    except BaseException:
        try:
            if ledger.job(token)["status"] == "running":
                ledger.abort_staging_compaction(token)
        except Exception:
            pass
        raise
    finally:
        del mapping

    result = {
        "owner_token": token,
        "compacted_successes": compacted,
        "rows_written": next_row,
        "resumed_publication": False,
        "shard_path": str(shard_path),
        "mapping_path": str(mapping_path),
    }
    _write_json_atomic(maintenance / f"compaction-{token:08d}.json", result)
    return result
