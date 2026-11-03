"""Small in-memory records for schema and serialization tests."""

from protein_scramble import (
    MotifResult,
    PredictionManifestEntry,
    SecondaryStructureRecord,
    SequenceRecord,
    SequenceTrajectory,
    StructureRecord,
)


def sequence_record() -> SequenceRecord:
    """Return a minimal sequence with provenance metadata."""

    return SequenceRecord("fixture-seq-1", "ACDE", {"source": "synthetic"}, "parent-1")


def structure_record() -> StructureRecord:
    """Return a two-residue, two-atom-per-residue structure fixture."""

    return StructureRecord(
        "fixture-structure-1",
        "fixture-seq-1",
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
        ("N", "CA", "N", "CA"),
        ("ALA", "ALA", "CYS", "CYS"),
        (1, 1, 2, 2),
        ("A", "A", "A", "A"),
        (91.0, 87.0),
        0.72,
        {"source": "synthetic"},
    )


def trajectory_record() -> SequenceTrajectory:
    """Return a complete deterministic trajectory fixture."""

    return SequenceTrajectory("fixture-seq-1", "fixture-seq-2", ("fixture-seq-1", "fixture-seq-2"), (1.0, 0.0), seed=7)


def prediction_entries() -> tuple[PredictionManifestEntry, ...]:
    """Return pending, successful, and failed manifest fixtures."""

    return (
        PredictionManifestEntry("fixture-seq-1", "pending"),
        PredictionManifestEntry("fixture-seq-2", "success", output_path="fixture-seq-2.zarr", metadata={"model": "mock"}),
        PredictionManifestEntry("fixture-seq-3", "failure", error_type="OOM", error_message="synthetic failure"),
    )


def secondary_structure_record() -> SecondaryStructureRecord:
    """Return a six-residue pydssp-label fixture."""

    return SecondaryStructureRecord("fixture-seq-1", "HHEECC", metadata={"source": "synthetic"})


def motif_result() -> MotifResult:
    """Return a small aggregate motif fixture."""

    return MotifResult("ACD", 0, ("fixture-seq-1",), {"source": "synthetic"})
