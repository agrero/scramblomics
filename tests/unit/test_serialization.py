from protein_scramble import (
    MotifResult,
    PredictionManifestEntry,
    SecondaryStructureRecord,
    SequenceRecord,
    SequenceTrajectory,
    StructureRecord,
)
from tests.fixtures.synthetic import (
    motif_result,
    prediction_entries,
    secondary_structure_record,
    sequence_record,
    structure_record,
    trajectory_record,
)
from protein_scramble.serialization import from_dict, to_dict


def test_sequence_serialization_round_trip():
    value = SequenceRecord("seq-1", "acd", {"source": "fixture"})
    assert from_dict(SequenceRecord, to_dict(value)) == value


def test_structure_metadata_serialization_round_trip():
    value = structure_record()
    assert from_dict(StructureRecord, to_dict(value)) == value


def test_all_record_families_round_trip_without_metadata_loss():
    values = (
        sequence_record(),
        structure_record(),
        trajectory_record(),
        *prediction_entries(),
        secondary_structure_record(),
        motif_result(),
    )
    types = (SequenceRecord, StructureRecord, SequenceTrajectory, PredictionManifestEntry, PredictionManifestEntry, PredictionManifestEntry, SecondaryStructureRecord, MotifResult)
    assert tuple(from_dict(record_type, to_dict(value)) for record_type, value in zip(types, values)) == values
