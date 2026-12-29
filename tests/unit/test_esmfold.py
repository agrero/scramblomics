import pytest

from protein_scramble import ESMFoldSettings, SequenceRecord
from protein_scramble.prediction import ESMFoldPredictor, _structures_from_esmfold_output


def test_esmfold_settings_record_model_revision_cache_and_runtime_controls():
    settings = ESMFoldSettings(revision="rev-abc123", cache_dir="/models", num_recycles=3, chunk_size=64, precision="float32")
    assert settings.as_dict() == {
        "model_name": "facebook/esmfold_v1",
        "revision": "rev-abc123",
        "cache_dir": "/models",
        "num_recycles": 3,
        "chunk_size": 64,
        "precision": "float32",
    }


def test_esmfold_settings_reject_unsupported_low_precision():
    with pytest.raises(ValueError, match="requires float32"):
        ESMFoldSettings(precision="float16")


def test_esmfold_predictor_accepts_injected_batch_adapter():
    class Adapter:
        def predict_batch(self, records, device):
            return {record.sequence_id: object() for record in records}

    predictor = ESMFoldPredictor(lambda: Adapter(), device="cuda:0")
    assert set(predictor.predict_batch((SequenceRecord("s", "ACD"),), "cuda:0")) == {"s"}


def test_esmfold_output_expands_all_valid_atom37_coordinates_and_confidence():
    torch = pytest.importorskip("torch", reason="torch is required for model-output conversion")
    positions = torch.full((2, 2, 2, 14, 3), -1.0)
    for batch_index in range(2):
        for residue_index in range(2):
            for atom14_index in range(14):
                value = 1000 + batch_index * 100 + residue_index * 10 + atom14_index
                positions[1, batch_index, residue_index, atom14_index] = torch.tensor((value, value + 1, value + 2))
    atom_mapping = torch.arange(37).remainder(14).expand(2, 2, 37).clone()
    atom_exists = torch.zeros((2, 2, 37), dtype=torch.bool)
    atom_exists[0, 0, :5] = True
    atom_exists[0, 1, :4] = True
    atom_exists[1, 0, :3] = True
    output = {
        "positions": positions,
        "residx_atom37_to_atom14": atom_mapping,
        "atom37_atom_exists": atom_exists,
        "plddt": torch.full((2, 2, 37), 0.8),
        "ptm": torch.tensor([0.7, 0.8]),
    }
    one, two = _structures_from_esmfold_output(
        (SequenceRecord("one", "AC"), SequenceRecord("two", "G")),
        output,
        model_metadata={"model_name": "facebook/esmfold_v1", "revision": "rev-abc123"},
    ).values()
    assert one.atom_names == ("N", "CA", "C", "CB", "O", "N", "CA", "C", "CB")
    assert one.residue_indices == (1, 1, 1, 1, 1, 2, 2, 2, 2)
    assert one.coordinates[0] == (1000.0, 1001.0, 1002.0)
    assert one.coordinates[1] == (1001.0, 1002.0, 1003.0)
    assert one.plddt == pytest.approx((80.0, 80.0))
    assert one.ptm == pytest.approx(0.7)
    assert len(two.coordinates) == 3
    assert two.atom_names == ("N", "CA", "C")
    assert two.plddt == pytest.approx((80.0,))
    assert two.ptm == pytest.approx(0.8)
    assert two.metadata["atom_representation"] == "atom37"
    assert one.metadata["revision"] == "rev-abc123"
