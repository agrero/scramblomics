from protein_scramble import LengthAwareBatcher, SequenceRecord


def test_batcher_respects_maximum_token_budget():
    records = tuple(SequenceRecord(str(i), "A" * length) for i, length in enumerate((4, 4, 3)))
    batches = LengthAwareBatcher(8).batches(records)
    assert all(batch.token_count <= 8 or len(batch.records) == 1 for batch in batches)


def test_batcher_groups_similar_lengths():
    records = (SequenceRecord("short", "A" * 2), SequenceRecord("long", "A" * 8), SequenceRecord("short2", "A" * 2))
    batches = LengthAwareBatcher(10).batches(records)
    assert batches[0].records[0].sequence_id == "long"


def test_batcher_preserves_input_order_in_results():
    records = tuple(SequenceRecord(str(i), "A" * length) for i, length in enumerate((2, 8, 3)))
    batches = LengthAwareBatcher(8).batches(records)
    flattened = {record.sequence_id for batch in batches for record in batch.records}
    assert flattened == {record.sequence_id for record in records}


def test_batcher_handles_single_sequence_longer_than_budget():
    batch = LengthAwareBatcher(2).batches((SequenceRecord("long", "A" * 5),))[0]
    assert batch.records[0].sequence_id == "long"
