"""Tests for the fixed-width, filesystem-backed prediction ledger."""

import multiprocessing as mp
import json
import time

import pytest

from protein_scramble import SequenceRecord
from protein_scramble.errors import ProcessingError
from protein_scramble.prediction_ledger import FilesystemPredictionLedger, PendingShardAudit


def _records(count):
    return tuple(SequenceRecord(f"seq-{index}", "ACDE") for index in range(count))


def _claim_worker(root, records, job_id, output):
    ledger = FilesystemPredictionLedger(root, records)
    owner = ledger.register_job(job_id, deadline_epoch=time.time() + 60)
    claimed = []
    while True:
        batch = ledger.claim(owner, 3)
        if not batch:
            break
        claimed.extend(batch)
        for index in batch:
            ledger.complete(owner, index, shard_token=owner, shard_row=index)
    ledger.finish_job(owner)
    output.put(claimed)


def test_prediction_ledger_serializes_concurrent_claims_without_duplicates(tmp_path):
    records = _records(100)
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    context = mp.get_context("spawn")
    output = context.Queue()
    processes = [
        context.Process(target=_claim_worker, args=(str(tmp_path / "ledger"), records, f"job-{index}", output))
        for index in range(2)
    ]
    for process in processes:
        process.start()
    claimed = [output.get(timeout=30) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    combined = [index for worker_claims in claimed for index in worker_claims]
    assert len(combined) == 100
    assert len(set(combined)) == 100
    assert ledger.counts() == {"pending": 0, "claimed": 0, "success": 100, "failure": 0}


def test_prediction_ledger_retries_then_records_terminal_failure(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(2))
    owner = ledger.register_job("retry-job", deadline_epoch=time.time() + 60)
    first_claim = ledger.claim(owner, 1)
    assert first_claim == (0,)
    assert ledger.fail(owner, 0, error_type="RuntimeError", error_message="first", max_attempts=2)
    assert ledger.claim(owner, 1) == (0,)
    assert not ledger.fail(owner, 0, error_type="RuntimeError", error_message="second", max_attempts=2)
    assert ledger.status(0)["status"] == "failure"
    assert ledger.retry_failed() == 1
    assert ledger.claim(owner, 1) == (0,)
    assert ledger.status(0)["attempts"] == 1


def test_prediction_ledger_completes_batch_after_shard_commit(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(3))
    owner = ledger.register_job("batch", deadline_epoch=time.time() + 60)
    claimed = ledger.claim(owner, 3)
    ledger.complete_many(owner, tuple((index, owner, row) for row, index in enumerate(claimed)))

    assert ledger.counts() == {"pending": 0, "claimed": 0, "success": 3, "failure": 0}
    assert ledger.successful_locations() == ((0, owner, 0), (1, owner, 1), (2, owner, 2))


def test_prediction_ledger_reclaims_claims_after_job_deadline(tmp_path):
    records = _records(3)
    ledger = FilesystemPredictionLedger(tmp_path, records)
    owner = ledger.register_job("expired", deadline_epoch=time.time() + 10)
    assert ledger.claim(owner, 2) == (0, 1)

    assert ledger.reclaim_expired(now=time.time() + 20, grace_seconds=0) == 2
    assert ledger.counts()["pending"] == 3
    next_owner = ledger.register_job("next", deadline_epoch=time.time() + 60)
    assert ledger.claim(next_owner, 2) == (0, 1)


def test_prediction_ledger_rejects_reordered_or_changed_input(tmp_path):
    FilesystemPredictionLedger(tmp_path, _records(2))

    with pytest.raises(ProcessingError, match="fingerprint"):
        FilesystemPredictionLedger(tmp_path, tuple(reversed(_records(2))))


def test_prediction_ledger_rejects_duplicate_input_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate sequence ID"):
        FilesystemPredictionLedger(tmp_path, (SequenceRecord("same", "ACD"), SequenceRecord("same", "EFG")))


def test_ledger_recovers_lock_only_for_confirmed_matching_job(tmp_path):
    records = _records(2)
    ledger = FilesystemPredictionLedger(tmp_path, records)
    ledger.lock_path.write_text(
        json.dumps({"owner": "claim:1", "pid": 12, "host": "compute-node", "slurm_job_id": "job-123"}),
        encoding="utf-8",
    )

    with pytest.raises(ProcessingError, match="does not match"):
        ledger.recover_stale_lock("job-other")
    assert ledger.lock_path.exists()
    assert ledger.recover_stale_lock("job-123")
    assert not ledger.lock_path.exists()
    assert ledger.counts()["pending"] == 2


def test_ledger_blocks_prediction_registration_during_compaction(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(2))
    prediction_owner = ledger.register_job("active-prediction", deadline_epoch=time.time() + 60)
    with pytest.raises(ProcessingError, match="requires all prediction jobs"):
        ledger.register_compaction(
            "too-early",
            shard_path=tmp_path / "compact.zarr",
            mapping_path=tmp_path / "mapping.npy",
        )

    ledger.finish_job(prediction_owner)
    token = ledger.register_compaction(
        "maintenance",
        shard_path=tmp_path / "compact.zarr",
        mapping_path=tmp_path / "mapping.npy",
    )
    assert token == 2
    with pytest.raises(ProcessingError, match="cannot register during shard compaction"):
        ledger.register_job("racing-job", deadline_epoch=time.time() + 60)


def test_reconcile_does_not_overwrite_another_jobs_live_claim(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(1))
    producing_owner = ledger.register_job("finished-producer", deadline_epoch=time.time() + 60)
    competing_owner = ledger.register_job("live-claimer", deadline_epoch=time.time() + 60)
    assert ledger.claim(competing_owner, 1) == (0,)
    ledger.finish_job(producing_owner)

    assert not ledger.reconcile_success(0, shard_token=producing_owner, shard_row=0)
    assert ledger.status(0)["status"] == "claimed"
    assert ledger.status(0)["owner_token"] == competing_owner


def test_finished_job_with_pending_shard_audit_blocks_new_registration(tmp_path):
    records = _records(1)
    ledger = FilesystemPredictionLedger(tmp_path, records)
    owner = ledger.register_job(
        "interrupted-finish",
        deadline_epoch=time.time() + 60,
        shard_path=str(tmp_path / "structures" / "interrupted.zarr"),
    )
    already_registered = ledger.register_job("already-running", deadline_epoch=time.time() + 60)
    assert ledger.claim(owner, 1) == (0,)
    assert ledger.claim(already_registered, 1) == ()
    ledger.finish_job(owner, audit_required=True)

    assert ledger.pending_job_audits() == (owner,)
    with pytest.raises(ProcessingError, match="finished shard needs reconciliation"):
        ledger.register_job("next", deadline_epoch=time.time() + 60)
    with pytest.raises(PendingShardAudit, match="before new sequences can be claimed"):
        ledger.claim(already_registered, 1)

    ledger.mark_job_audits_complete((owner,))
    assert ledger.pending_job_audits() == ()
    assert ledger.claim(already_registered, 1) == (0,)
    assert ledger.register_job("next", deadline_epoch=time.time() + 60) == owner + 2


def test_scheduler_reclaim_marks_terminal_shard_for_preclaim_audit(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(1))
    owner = ledger.register_job(
        "scheduler-stopped",
        deadline_epoch=time.time() + 60,
        shard_path=str(tmp_path / "scheduler-stopped.zarr"),
    )
    assert ledger.claim(owner, 1) == (0,)

    assert ledger.reclaim_scheduler_finished({owner: "CANCELLED"}) == 1
    assert ledger.pending_job_audits() == (owner,)


def test_retry_failed_waits_for_pending_shard_audit(tmp_path):
    ledger = FilesystemPredictionLedger(tmp_path, _records(1))
    owner = ledger.register_job(
        "failed-with-shard",
        deadline_epoch=time.time() + 60,
        shard_path=str(tmp_path / "failed.zarr"),
    )
    assert ledger.claim(owner, 1) == (0,)
    assert not ledger.fail(owner, 0, error_type="ValueError", error_message="bad sequence", max_attempts=1)
    ledger.finish_job(owner, audit_required=True)

    with pytest.raises(PendingShardAudit):
        ledger.retry_failed()
    ledger.mark_job_audits_complete((owner,))
    assert ledger.retry_failed() == 1
    assert ledger.status(0)["status"] == "pending"
