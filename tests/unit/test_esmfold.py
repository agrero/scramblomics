import pytest

from protein_scramble import ESMFoldSettings, SequenceRecord
from protein_scramble.prediction import ESMFoldPredictor, _structures_from_esmfold_output


def test_esmfold_settings_record_model_cache_and_runtime_controls():
    settings = ESMFoldSettings(cache_dir="/models", num_recycles=3, chunk_size=64, precision="float16")
    assert settings.as_dict() == {
        "model_name": "facebook/esmfold_v1",
        "cache_dir": "/models",
        "num_recycles": 3,
        "chunk_size": 64,
        "precision": "float16",
    }


def test_esmfold_predictor_accepts_injected_batch_adapter():
    class Adapter:
        def predict_batch(self, records, device):
            return {record.sequence_id: object() for record in records}

    predictor = ESMFoldPredictor(lambda: Adapter(), device="cuda:0")
    assert set(predictor.predict_batch((SequenceRecord("s", "ACD"),), "cuda:0")) == {"s"}


def test_esmfold_output_converts_ca_coordinates_and_confidence():
    torch = pytest.importorskip("torch", reason="torch is required for model-output conversion")
    output = {
        "positions": torch.zeros((1, 1, 3, 4, 3)),
        "plddt": torch.tensor([[0.8, 0.9, 1.0]]),
        "ptm": torch.tensor([0.7]),
    }
    result = _structures_from_esmfold_output((SequenceRecord("s", "ACD"),), output)["s"]
    assert result.atom_names == ("CA", "CA", "CA")
    assert result.plddt == pytest.approx((80.0, 90.0, 100.0))
    assert result.ptm == pytest.approx(0.7)
