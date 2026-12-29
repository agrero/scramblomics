"""Tests for the single-node prediction command's exit status."""

from pathlib import Path
import runpy


_SCRIPT_MODULE = runpy.run_path(
    str(Path(__file__).parents[2] / "scripts" / "predict_esmfold.py")
)
_EXIT_CODE = _SCRIPT_MODULE["_exit_code"]
_PARSER = _SCRIPT_MODULE["parser"]


def test_prediction_cli_succeeds_when_backlog_is_clean_or_resumable():
    report = {
        "job_shard_audit": {"ok": True},
        "ledger_counts": {"failure": 0, "pending": 10},
        "stop_reason": "time_reserve_reached",
    }
    assert _EXIT_CODE(report) == 0


def test_prediction_cli_fails_for_terminal_sequence_failures():
    report = {"job_shard_audit": {"ok": True}, "ledger_counts": {"failure": 1}}
    assert _EXIT_CODE(report) == 2


def test_prediction_cli_fails_for_storage_audit_errors():
    report = {"job_shard_audit": {"ok": False}, "ledger_counts": {"failure": 0}}
    assert _EXIT_CODE(report) == 2


def test_prediction_cli_defaults_match_single_v100_validation_settings():
    args = _PARSER().parse_args(["--input", "seqs.fasta", "--run-root", "run"])
    assert args.max_tokens == 512
    assert args.num_recycles == 1
    assert args.chunk_size == 64
    assert args.precision == "float32"
