import pytest

from protein_scramble import PredictionManifestEntry, PredictionStatus, SequenceTrajectory, TrajectoryStatus, ValidationError


def test_success_manifest_requires_output_path():
    with pytest.raises(ValidationError, match="output_path"):
        PredictionManifestEntry("seq-1", PredictionStatus.SUCCESS)


def test_failure_manifest_requires_error_message():
    with pytest.raises(ValidationError, match="error_message"):
        PredictionManifestEntry("seq-1", PredictionStatus.FAILURE)


def test_trajectory_rejects_string_complete_status_that_does_not_reach_target():
    with pytest.raises(ValidationError, match="target_id"):
        SequenceTrajectory("start", "target", ("start",), (1.0,), status="complete")


def test_partial_trajectory_may_stop_before_target():
    record = SequenceTrajectory("start", "target", ("start",), (1.0,), status=TrajectoryStatus.PARTIAL)
    assert record.status is TrajectoryStatus.PARTIAL
