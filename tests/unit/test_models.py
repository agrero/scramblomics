import pytest

from protein_scramble import (
    MotifResult,
    PredictionManifestEntry,
    PredictionStatus,
    SecondaryStructureRecord,
    SequenceRecord,
    SequenceTrajectory,
    StructureRecord,
    TrajectoryStatus,
    ValidationError,
)


def test_sequence_record_requires_identifier_and_sequence():
    with pytest.raises(ValidationError):
        SequenceRecord("", "ACD")
    with pytest.raises(ValidationError):
        SequenceRecord("seq-1", "")


def test_sequence_record_rejects_invalid_residue_symbols():
    with pytest.raises(ValidationError, match="invalid"):
        SequenceRecord("seq-1", "ACD!")


def test_structure_record_validates_coordinate_shape():
    with pytest.raises(ValidationError, match="shape"):
        StructureRecord("s", "q", ((1.0, 2.0),), ("CA",), ("ALA",), (1,), ("A",))


def test_structure_record_rejects_mismatched_atom_metadata():
    with pytest.raises(ValidationError, match="metadata"):
        StructureRecord("s", "q", ((1.0, 2.0, 3.0),), ("CA", "CB"), ("ALA",), (1,), ("A",))


def test_full_atom_structure_record_derives_ca_and_backbone_views():
    atom_names = ("N", "CA", "C", "O", "CB") * 2
    coordinates = tuple((float(index), float(index + 1), float(index + 2)) for index in range(len(atom_names)))
    record = StructureRecord(
        "s", "q", coordinates, atom_names, ("ALA",) * 5 + ("GLY",) * 5,
        (1,) * 5 + (2,) * 5, ("A",) * 10,
    )

    assert record.ca_coordinates == (coordinates[1], coordinates[6])
    assert record.backbone_coordinates == (
        (coordinates[0], coordinates[1], coordinates[2], coordinates[3]),
        (coordinates[5], coordinates[6], coordinates[7], coordinates[8]),
    )


def test_structure_record_backbone_view_reports_missing_atoms():
    record = StructureRecord("s", "q", ((1, 2, 3),), ("CA",), ("ALA",), (1,), ("A",))
    assert record.ca_coordinates == ((1.0, 2.0, 3.0),)
    with pytest.raises(ValidationError, match="missing backbone atoms"):
        _ = record.backbone_coordinates


def test_trajectory_record_preserves_ordered_path():
    record = SequenceTrajectory("start", "target", ("start", "mid", "target"), (2, 1, 0))
    assert record.path == ("start", "mid", "target")
    assert record.status is TrajectoryStatus.COMPLETE


def test_prediction_manifest_distinguishes_pending_success_and_failure():
    assert PredictionManifestEntry("a", PredictionStatus.PENDING).status is PredictionStatus.PENDING
    assert PredictionManifestEntry("b", "success", output_path="b.zarr").status is PredictionStatus.SUCCESS
    failed = PredictionManifestEntry("c", "failure", error_message="out of memory")
    assert failed.status is PredictionStatus.FAILURE


def test_secondary_structure_record_validates_residue_count():
    record = SecondaryStructureRecord("seq", "HHEECC")
    assert record.residue_count == 6
    with pytest.raises(ValidationError, match="invalid"):
        SecondaryStructureRecord("seq", "HH?")


def test_motif_result_round_trips_through_serialized_form():
    record = MotifResult("glygly", 4, ("seq-1", "seq-2"))
    from protein_scramble.serialization import from_dict, to_dict

    restored = from_dict(MotifResult, to_dict(record))
    assert restored == record
