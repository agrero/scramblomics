from protein_scramble import SequenceRecord
from protein_scramble.fixture_pipeline import run_fixture_pipeline


def test_fixture_pipeline_runs_from_sequence_to_annotation(tmp_path):
    result = run_fixture_pipeline((SequenceRecord("s1", "ACD"),), tmp_path)
    assert result.successful_predictions == 1
    assert result.exported_structures[0].exists()


def test_fixture_pipeline_is_restartable(tmp_path):
    records = (SequenceRecord("s1", "ACD"),)
    first = run_fixture_pipeline(records, tmp_path)
    second = run_fixture_pipeline(records, tmp_path)
    assert first.prediction_manifest.read_text() == second.prediction_manifest.read_text()


def test_fixture_pipeline_preserves_identifiers(tmp_path):
    result = run_fixture_pipeline((SequenceRecord("stable-id", "ACD"),), tmp_path)
    assert "stable-id" in result.prediction_manifest.read_text()
    assert "stable-id" in result.annotation_manifest.read_text()


def test_fixture_pipeline_writes_expected_manifest(tmp_path):
    result = run_fixture_pipeline((SequenceRecord("s1", "ACD"),), tmp_path)
    assert '"status": "success"' in result.prediction_manifest.read_text()


def test_fixture_export_can_be_reopened(tmp_path):
    result = run_fixture_pipeline((SequenceRecord("s1", "ACD"),), tmp_path)
    assert result.exported_structures[0].read_text().startswith("ATOM")
