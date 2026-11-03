import logging

import pytest

from protein_scramble.errors import ProcessingError, ValidationError
from protein_scramble.logging import get_logger


def test_validation_error_contains_field_context():
    error = ValidationError("must be present", field="sequence")
    assert error.field == "sequence"
    assert "sequence" in str(error)


def test_processing_error_contains_record_identifier():
    error = ProcessingError("prediction failed", record_id="seq-7")
    assert error.record_id == "seq-7"
    assert "seq-7" in str(error)


def test_logging_includes_stage_and_record_identifier(caplog):
    with caplog.at_level(logging.INFO):
        get_logger("pipeline", stage="predict", record_id="seq-7").info("started")
    record = caplog.records[-1]
    assert record.stage == "predict"
    assert record.record_id == "seq-7"
