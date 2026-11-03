from protein_scramble import SequenceRecord
from protein_scramble.sequence_io import read_fasta, read_tsv, write_fasta, write_tsv


def test_indexed_text_reader_preserves_sequence_ids(tmp_path):
    path = tmp_path / "input.fasta"
    path.write_text(">first description\nACD\n>second\nEFG\n", encoding="utf-8")
    assert [record.sequence_id for record in read_fasta(path)] == ["first", "second"]


def test_sequence_reader_rejects_malformed_records(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("only-one-field\n", encoding="utf-8")
    import pytest
    from protein_scramble import ValidationError

    with pytest.raises(ValidationError):
        tuple(read_tsv(path))


def test_sequence_writer_round_trip(tmp_path):
    records = (SequenceRecord("a", "ACD"), SequenceRecord("b", "EFG"))
    path = tmp_path / "roundtrip.fasta"
    write_fasta(records, path)
    assert tuple(read_fasta(path)) == records
    tsv = tmp_path / "roundtrip.tsv"
    write_tsv(records, tsv)
    assert tuple(read_tsv(tsv)) == records
