"""Tests for the streaming sequence-input profile command."""

from pathlib import Path
import runpy

import pytest


def test_profile_reports_length_distribution_and_over_budget_count(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    profile_input = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "profile_sequence_input.py")
    )["profile_input"]
    input_path = tmp_path / "sequences.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_id": ["short", "medium", "long"],
                "sequence": ["AC", "ACDE", "ACDEFG"],
            }
        ),
        input_path,
        row_group_size=1,
    )

    report = profile_input(input_path, max_tokens=4)

    assert report["sequence_count"] == 3
    assert report["total_residues"] == 12
    assert report["length_min"] == 2
    assert report["length_max"] == 6
    assert report["sequences_longer_than_batch_budget"] == 1
    assert report["over_budget_sequences_are_truncated"] is False
