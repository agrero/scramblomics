from protein_scramble import PredictionManifest, PredictionManifestEntry, PredictionStatus


def test_successful_prediction_is_not_overwritten(tmp_path):
    manifest = PredictionManifest(tmp_path / "manifest.jsonl")
    success = PredictionManifestEntry("seq", PredictionStatus.SUCCESS, output_path="seq.zarr")
    manifest.append(success)
    manifest.append(PredictionManifestEntry("seq", PredictionStatus.FAILURE, error_message="later"))
    assert manifest.entries()["seq"] == success


def test_manifest_resume_skips_completed_records(tmp_path):
    manifest = PredictionManifest(tmp_path / "manifest.jsonl")
    manifest.append(PredictionManifestEntry("done", "success", output_path="done.zarr"))
    manifest.append(PredictionManifestEntry("pending", "pending"))
    assert manifest.pending(("done", "pending", "new")) == ("pending", "new")


def test_manifest_records_model_and_runtime_settings(tmp_path):
    manifest = PredictionManifest(tmp_path / "manifest.jsonl")
    entry = PredictionManifestEntry("seq", "success", output_path="seq.zarr", metadata={"model": "esmfold", "runtime_seconds": 1.2})
    manifest.append(entry)
    assert manifest.entries()["seq"].metadata["model"] == "esmfold"
