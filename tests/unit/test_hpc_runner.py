"""End-to-end tests for the single-node prediction job coordinator."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest

from protein_scramble import MockPredictor, PredictionWorker, SequenceRecord
from protein_scramble.hpc_runner import (
    _ParquetSequenceInput,
    _audit_budget_seconds,
    _startup_audit_budget_seconds,
    _slurm_terminal_jobs,
    audit_prediction_run,
    compact_prediction_run,
    read_sequence_input,
    run_esmfold_job,
)
from protein_scramble.prediction import ESMFoldSettings
from protein_scramble.prediction_ledger import FilesystemPredictionLedger
from protein_scramble.storage import ZarrStructureShard


def _mock_factory(device):
    return MockPredictor()


def _broken_factory(device):
    raise RuntimeError("intentional worker startup failure")


def test_parquet_sequence_input_reads_stable_indices_with_bounded_row_group_cache(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    input_path = tmp_path / "sequences.parquet"
    table = pa.table(
        {
            "sequence_id": [f"seq-{index}" for index in range(6)],
            "sequence": ["ACD", "EFG", "HIK", "LMN", "PQR", "STV"],
            "ignored": list(range(6)),
        }
    )
    pq.write_table(table, input_path, row_group_size=2)

    records = read_sequence_input(input_path)
    assert len(records) == 6
    assert records[0] == SequenceRecord("seq-0", "ACD")
    assert records[3] == SequenceRecord("seq-3", "LMN")
    assert records[-1] == SequenceRecord("seq-5", "STV")
    assert tuple(record.sequence_id for record in records[1:5]) == tuple(
        f"seq-{index}" for index in range(1, 5)
    )
    assert len(records._cache) <= 2


def test_parquet_input_batches_bound_memory_for_a_single_large_row_group(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    input_path = tmp_path / "one-row-group.parquet"
    pq.write_table(
        pa.table({"sequence_id": [f"seq-{index}" for index in range(10)], "sequence": ["ACD"] * 10}),
        input_path,
        row_group_size=10,
    )
    records = _ParquetSequenceInput(input_path, batch_size=2)

    assert records[0] == SequenceRecord("seq-0", "ACD")
    assert records[5] == SequenceRecord("seq-5", "ACD")
    assert records[6] == SequenceRecord("seq-6", "ACD")
    assert records[9] == SequenceRecord("seq-9", "ACD")
    assert max(len(cursor["ids"]) for cursor in records._cache.values()) <= 2


def test_shutdown_audit_budget_leaves_time_for_report_and_cleanup():
    assert _audit_budget_seconds(1_300, 300, now=1_000) == 240
    assert _audit_budget_seconds(1_040, 300, now=1_000) == 0
    assert _startup_audit_budget_seconds(1_300, 300, now=1_000) == 0
    assert _startup_audit_budget_seconds(1_600, 300, now=1_000) == 300


def test_job_commits_shard_rows_then_audit_confirms_ledger(tmp_path):
    records = tuple(SequenceRecord(f"seq-{index}", "ACDE") for index in range(5))
    report = run_esmfold_job(
        records,
        run_root=tmp_path,
        job_id="test-job",
        deadline_epoch=time.time() + 60,
        settings=ESMFoldSettings(model_name="mock"),
        devices=("cpu",),
        max_tokens=20,
        claim_batch_size=2,
        time_reserve_seconds=0,
        predictor_factory=_mock_factory,
    )

    assert report["completed_this_job"] == 5
    assert report["ledger_counts"] == {"pending": 0, "claimed": 0, "success": 5, "failure": 0}
    assert report["job_shard_audit"]["ok"]
    audit = audit_prediction_run(records, run_root=tmp_path)
    assert audit["ok"]
    assert audit["successful_locations_checked"] == 5
    assert audit["missing_rows"] == []
    assert audit["orphan_rows"] == []


def test_two_runner_jobs_race_on_one_backlog_without_duplicate_predictions(tmp_path):
    records = tuple(SequenceRecord(f"parallel-{index}", "ACDE") for index in range(20))
    start_barrier = threading.Barrier(2)

    def run_job(job_id):
        start_barrier.wait(timeout=10)
        return run_esmfold_job(
            records,
            run_root=tmp_path,
            job_id=job_id,
            deadline_epoch=time.time() + 60,
            settings=ESMFoldSettings(model_name="mock"),
            devices=("cpu",),
            max_tokens=20,
            claim_batch_size=2,
            time_reserve_seconds=0,
            predictor_factory=_mock_factory,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        reports = tuple(executor.map(run_job, ("parallel-a", "parallel-b")))

    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    audit = audit_prediction_run(records, run_root=tmp_path)
    assert sum(report["completed_this_job"] for report in reports) == len(records)
    assert all(report["job_shard_audit"]["ok"] for report in reports)
    assert ledger.counts() == {"pending": 0, "claimed": 0, "success": 20, "failure": 0}
    assert ledger.pending_job_audits() == ()
    assert audit["ok"]
    assert audit["successful_locations_checked"] == 20


def test_next_job_repairs_finished_job_orphan_before_claiming(tmp_path):
    records = (SequenceRecord("orphan-on-exit", "ACDE"),)
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    shard_path = tmp_path / "structures" / "interrupted.zarr"
    shard_path.parent.mkdir()
    owner = ledger.register_job(
        "interrupted",
        deadline_epoch=time.time() + 60,
        shard_path=str(shard_path),
    )
    assert ledger.claim(owner, 1) == (0,)
    structure = PredictionWorker(
        lambda: MockPredictor(), device="cpu", max_tokens=20
    ).predict_with_structures(records)[1]["orphan-on-exit"]
    with ZarrStructureShard(shard_path) as shard:
        shard.append(structure)
    # Simulate a process interruption after releasing its claim but before its
    # normal end-of-job orphan repair was recorded as complete.
    ledger.finish_job(owner, audit_required=True)

    report = run_esmfold_job(
        records,
        run_root=tmp_path,
        job_id="next-job",
        deadline_epoch=time.time() + 60,
        settings=ESMFoldSettings(model_name="mock"),
        devices=("cpu",),
        max_tokens=20,
        claim_batch_size=1,
        time_reserve_seconds=0,
        predictor_factory=_mock_factory,
    )

    assert report["completed_this_job"] == 0
    assert ledger.status(0)["status"] == "success"
    assert ledger.status(0)["shard_token"] == owner
    assert ledger.pending_job_audits() == ()
    assert audit_prediction_run(records, run_root=tmp_path)["ok"]


def test_audit_repair_adopts_matching_orphan_from_finished_job(tmp_path):
    records = (SequenceRecord("orphan", "ACDE"),)
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    shard_path = tmp_path / "structures" / "orphan-job.zarr"
    shard_path.parent.mkdir()
    owner = ledger.register_job("orphan-job", deadline_epoch=time.time() + 60, shard_path=str(shard_path))
    assert ledger.claim(owner, 1) == (0,)
    _, structures = PredictionWorker(lambda: MockPredictor(), device="cpu", max_tokens=20).predict_with_structures(records)
    with ZarrStructureShard(shard_path) as shard:
        shard.append(structures["orphan"])
    ledger.finish_job(owner)

    uncorrected = audit_prediction_run(records, run_root=tmp_path, shard_tokens=(owner,))
    assert not uncorrected["ok"]
    assert len(uncorrected["orphan_rows"]) == 1
    result = audit_prediction_run(records, run_root=tmp_path, repair=True)
    assert result["adopted_orphan_rows"] == 1
    assert result["ok"]
    assert ledger.counts()["success"] == 1


def test_audit_repair_preserves_another_live_jobs_claim(tmp_path):
    records = (SequenceRecord("held", "ACDE"),)
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    producer = ledger.register_job("producer", deadline_epoch=time.time() + 60)
    path = tmp_path / "structures" / "producer.zarr"
    path.parent.mkdir()
    structure = PredictionWorker(lambda: MockPredictor(), device="cpu", max_tokens=20).predict_with_structures(records)[1]["held"]
    with ZarrStructureShard(path) as shard:
        shard.append(structure)
    ledger.set_job_shard_path(producer, path)
    ledger.finish_job(producer)
    live_owner = ledger.register_job("live-owner", deadline_epoch=time.time() + 60)
    assert ledger.claim(live_owner, 1) == (0,)

    audit = audit_prediction_run(records, run_root=tmp_path, repair=True)
    assert not audit["ok"]
    assert audit["orphan_rows"][0]["sequence_id"] == "held"
    assert ledger.status(0)["status"] == "claimed"
    assert ledger.status(0)["owner_token"] == live_owner


def test_compaction_repoints_successes_and_deactivates_source_shards(tmp_path):
    records = tuple(SequenceRecord(f"seq-{index}", "ACDE") for index in range(1_000))
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    factory = lambda: MockPredictor()
    structures = PredictionWorker(factory, device="cpu", max_tokens=20).predict_with_structures(records)[1]

    for shard_number in range(2):
        indices = tuple(range(shard_number * 500, (shard_number + 1) * 500))
        path = tmp_path / "structures" / f"source-{shard_number}.zarr"
        path.parent.mkdir(parents=True, exist_ok=True)
        owner = ledger.register_job(
            f"source-{shard_number}",
            deadline_epoch=time.time() + 60,
            shard_path=str(path),
        )
        claimed = ledger.claim(owner, 500)
        assert claimed == indices
        with ZarrStructureShard(path) as shard:
            rows = shard.append_many(structures[records[index].sequence_id] for index in claimed)
            ledger.complete_many(owner, tuple((index, owner, row) for index, row in zip(claimed, rows)))
        ledger.finish_job(owner)

    report = compact_prediction_run(records, run_root=tmp_path)
    assert report["rows_written"] == 1_000
    assert ledger.counts()["success"] == 1_000
    assert {token for _, token, _ in ledger.successful_locations()} == {report["owner_token"]}
    audit = audit_prediction_run(records, run_root=tmp_path)
    assert audit["ok"]
    assert audit["successful_locations_checked"] == 1_000


def test_compaction_resumes_after_ledger_publication_interruption(tmp_path, monkeypatch):
    records = (SequenceRecord("first", "ACDE"), SequenceRecord("second", "EFGH"))
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    owner = ledger.register_job("source", deadline_epoch=time.time() + 60)
    claimed = ledger.claim(owner, 2)
    structures = PredictionWorker(lambda: MockPredictor(), device="cpu", max_tokens=20).predict_with_structures(records)[1]
    shard_path = tmp_path / "structures" / "source.zarr"
    shard_path.parent.mkdir()
    with ZarrStructureShard(shard_path) as shard:
        rows = shard.append_many(structures[records[index].sequence_id] for index in claimed)
    ledger.set_job_shard_path(owner, shard_path)
    ledger.complete_many(owner, tuple((index, owner, row) for index, row in zip(claimed, rows)))
    ledger.finish_job(owner)

    write_metadata = FilesystemPredictionLedger._write_metadata
    failed_once = False

    def fail_final_publication(self, metadata):
        nonlocal failed_once
        compaction = next(
            (job for job in metadata["jobs"].values() if job.get("kind") == "compaction"),
            None,
        )
        if compaction and compaction.get("status") == "finished" and not failed_once:
            failed_once = True
            raise OSError("simulated interruption after state repoint")
        return write_metadata(self, metadata)

    monkeypatch.setattr(FilesystemPredictionLedger, "_write_metadata", fail_final_publication)
    try:
        compact_prediction_run(records, run_root=tmp_path)
    except OSError as exc:
        assert "simulated interruption" in str(exc)
    else:
        raise AssertionError("compaction publication unexpectedly completed")
    monkeypatch.setattr(FilesystemPredictionLedger, "_write_metadata", write_metadata)

    resumed = compact_prediction_run(records, run_root=tmp_path)
    assert resumed["resumed_publication"]
    assert ledger.counts()["success"] == 2
    assert {token for _, token, _ in ledger.successful_locations()} == {resumed["owner_token"]}
    assert audit_prediction_run(records, run_root=tmp_path)["ok"]


def test_failed_job_writes_report_and_releases_claims(tmp_path):
    records = (SequenceRecord("seq", "ACDE"),)
    try:
        run_esmfold_job(
            records,
            run_root=tmp_path,
            job_id="broken-job",
            deadline_epoch=time.time() + 60,
            settings=ESMFoldSettings(model_name="mock"),
            devices=("cpu",),
            time_reserve_seconds=0,
            predictor_factory=_broken_factory,
        )
    except RuntimeError as exc:
        assert "worker exited" in str(exc)
    else:
        raise AssertionError("broken worker unexpectedly succeeded")

    reports = tuple((tmp_path / "reports").glob("job-*.json"))
    assert len(reports) == 1
    payload = __import__("json").loads(reports[0].read_text())
    assert payload["stop_reason"] == "job_error"
    assert payload["released_claims"] == 1
    assert payload["ledger_counts"]["pending"] == 1
    assert payload["job_shard_audit"]["ok"]


def test_audit_reports_unfinished_ranges_with_large_synthetic_input(tmp_path):
    records = tuple(SequenceRecord(f"large-{index}", "ACDE") for index in range(50_000))
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    owner = ledger.register_job("large-job", deadline_epoch=time.time() + 60)
    indices = ledger.claim(owner, 20)
    _, structures = PredictionWorker(lambda: MockPredictor(), device="cpu", max_tokens=100).predict_with_structures(
        tuple(records[index] for index in indices)
    )
    shard_path = tmp_path / "structures" / "large.zarr"
    shard_path.parent.mkdir()
    with ZarrStructureShard(shard_path) as shard:
        rows = shard.append_many(structures[records[index].sequence_id] for index in indices)
    ledger.set_job_shard_path(owner, shard_path)
    ledger.complete_many(owner, tuple((index, owner, row) for index, row in zip(indices, rows)))
    ledger.finish_job(owner)

    audit = audit_prediction_run(records, run_root=tmp_path)
    assert audit["ok"]
    assert audit["successful_locations_checked"] == 20
    assert audit["ledger_counts"]["pending"] == 49_980


def test_scheduler_terminal_state_reclaims_claims_immediately(tmp_path, monkeypatch):
    from types import SimpleNamespace

    records = tuple(SequenceRecord(f"slurm-{index}", "ACDE") for index in range(3))
    ledger = FilesystemPredictionLedger(tmp_path / "ledger", records)
    owner = ledger.register_job("73142", deadline_epoch=time.time() + 10_000)
    assert ledger.claim(owner, 2) == (0, 1)

    def fake_run(command, **kwargs):
        if command[0] == "squeue":
            return SimpleNamespace(returncode=0, stdout="")
        assert command[0] == "sacct"
        return SimpleNamespace(returncode=0, stdout="73142|CANCELLED\n73142.batch|CANCELLED\n")

    monkeypatch.setattr("protein_scramble.hpc_runner.subprocess.run", fake_run)
    terminal = _slurm_terminal_jobs(ledger.running_jobs())
    assert terminal == {owner: "CANCELLED"}
    assert ledger.reclaim_scheduler_finished(terminal) == 2
    assert ledger.counts()["pending"] == 3
