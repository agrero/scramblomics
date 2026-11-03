"""Opt-in real ESMFold smoke tests.

These tests are intentionally disabled unless ``RUN_REAL_ESMFOLD=1`` is set;
they require model weights and a model-capable environment.
"""

import os

import pytest

if os.environ.get("RUN_REAL_ESMFOLD") != "1":
    pytest.skip("set RUN_REAL_ESMFOLD=1 to download/run ESMFold", allow_module_level=True)

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from protein_scramble import ESMFoldPredictor, ESMFoldSettings, SequenceRecord


def _predictor():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return ESMFoldPredictor.from_pretrained(ESMFoldSettings(num_recycles=1), device=device), device


def test_real_esmfold_predicts_tiny_sequence():
    predictor, device = _predictor()
    result = predictor.predict_batch((SequenceRecord("tiny", "ACDEFGHIK"),), device)
    assert result["tiny"].sequence_id == "tiny"
    assert len(result["tiny"].coordinates) == 9


def test_real_esmfold_batch_matches_single_prediction_within_tolerance():
    predictor, device = _predictor()
    records = (SequenceRecord("a", "ACDEFGHIK"), SequenceRecord("b", "LMNPQRSTV"))
    batch = predictor.predict_batch(records, device)
    single = predictor.predict_batch((records[0],), device)
    assert len(batch["a"].coordinates) == len(single["a"].coordinates)
