import pytest

from protein_scramble import SecondaryStructureRecord, SequenceRecord
from protein_scramble.motifs import (
    find_motif_matches,
    motif_position_statistics,
    summarize_motif_matches,
    write_motif_results_parquet,
)


def _matches():
    records = (SequenceRecord("s1", "ACDACD"), SequenceRecord("s2", "ACD"))
    return find_motif_matches(records, "ACD")


def test_motif_statistics_aligns_residue_positions():
    stats = motif_position_statistics(_matches(), {"s1": SecondaryStructureRecord("s1", "HECHEC"), "s2": SecondaryStructureRecord("s2", "HET")})
    assert stats[0] == {"H": 3}
    assert stats[2] == {"C": 2, "T": 1}


def test_motif_statistics_counts_secondary_structure_labels():
    stats = motif_position_statistics(_matches(), {"s1": SecondaryStructureRecord("s1", "HECHEC"), "s2": SecondaryStructureRecord("s2", "HET")})
    assert sum(stats[1].values()) == 3


def test_motif_statistics_handles_empty_match_set():
    assert motif_position_statistics((), {}) == {}


def test_motif_results_round_trip_through_parquet(tmp_path):
    pytest.importorskip("pyarrow", reason="install pyarrow for Parquet tests")
    import pandas as pd
    path = tmp_path / "motifs.parquet"
    write_motif_results_parquet(_matches(), path)
    assert len(pd.read_parquet(path)) == 3


def test_motif_results_can_be_aggregated():
    result = summarize_motif_matches(_matches())
    assert result.matching_sequence_ids == ("s1", "s2")
