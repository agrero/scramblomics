import pytest

from protein_scramble import SequenceRecord
from protein_scramble.motifs import find_motif_matches


def test_motif_matcher_finds_overlapping_windows():
    matches = find_motif_matches((SequenceRecord("s", "AAAA"),), "AAA")
    assert [match.start_position for match in matches] == [0, 1]


def test_motif_matcher_respects_sequence_boundaries():
    matches = find_motif_matches((SequenceRecord("s", "AA"),), "AAA")
    assert matches == ()


def test_motif_matcher_returns_stable_row_ids():
    match = find_motif_matches((SequenceRecord("s", "ACD"),), "ACD")[0]
    assert match.row_id == "s:0"


def test_motif_matcher_rejects_invalid_motif_length():
    with pytest.raises(ValueError):
        find_motif_matches((SequenceRecord("s", "ACD"),), "")
