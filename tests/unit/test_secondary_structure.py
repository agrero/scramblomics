import numpy as np
import pytest

from protein_scramble.secondary_structure import (
    AnnotationManifest,
    annotate_backbone_batch,
    backbone_to_pydssp_shape,
    secondary_structure_counts,
)


def _backend(_coordinates):
    return np.array([["H", "H", "E", "C"]], dtype=object)


def test_backbone_batch_is_converted_to_pydssp_shape():
    assert backbone_to_pydssp_shape(np.zeros((4, 3, 3))).shape == (1, 4, 3, 3)


def test_secondary_structure_labels_preserve_structure_ids():
    records = annotate_backbone_batch(("s1",), np.zeros((1, 4, 3, 3)), backend=_backend)
    assert records[0].sequence_id == "s1"
    assert records[0].labels == "HHEC"


def test_secondary_structure_counts_sum_to_residue_count():
    record = annotate_backbone_batch(("s1",), np.zeros((1, 4, 3, 3)), backend=_backend)[0]
    counts = secondary_structure_counts(record)
    assert sum(counts.values()) == record.residue_count


def test_missing_backbone_atoms_are_reported():
    with pytest.raises(ValueError):
        backbone_to_pydssp_shape(np.zeros((1, 2, 3)))


def test_malformed_structure_does_not_abort_batch():
    with pytest.raises(ValueError):
        annotate_backbone_batch(("s1", "s2"), np.zeros((1, 4, 3, 3)), backend=_backend)


def test_annotation_manifest_is_resumable(tmp_path):
    manifest = AnnotationManifest(tmp_path / "annotations.jsonl")
    record = annotate_backbone_batch(("s1",), np.zeros((1, 4, 3, 3)), backend=_backend)[0]
    manifest.append(record)
    manifest.append(record)
    assert manifest.completed() == {"s1"}
    assert len((tmp_path / "annotations.jsonl").read_text().splitlines()) == 1


def test_annotation_results_round_trip_through_parquet(tmp_path):
    pytest.importorskip("pyarrow", reason="install pyarrow for Parquet tests")
    import pandas as pd
    record = annotate_backbone_batch(("s1",), np.zeros((1, 4, 3, 3)), backend=_backend)[0]
    path = tmp_path / "secondary.parquet"
    pd.DataFrame([{"structure_id": record.sequence_id, "labels": record.labels}]).to_parquet(path, index=False)
    assert pd.read_parquet(path).iloc[0]["labels"] == "HHEC"
