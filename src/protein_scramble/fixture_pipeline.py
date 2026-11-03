"""Small restartable end-to-end pipeline used for validation fixtures."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .manifest import PredictionManifest
from .models import PredictionStatus, SequenceRecord, SecondaryStructureRecord
from .prediction import MockPredictor, PredictionWorker
from .secondary_structure import AnnotationManifest, annotate_backbone_batch
from .structure_export import write_pdb


@dataclass(frozen=True, slots=True)
class FixturePipelineResult:
    """Outputs and status counts from one fixture pipeline run."""

    prediction_manifest: Path
    annotation_manifest: Path
    exported_structures: tuple[Path, ...]
    successful_predictions: int


def run_fixture_pipeline(records: tuple[SequenceRecord, ...], output_dir: str | Path) -> FixturePipelineResult:
    """Run mock prediction, annotation, manifest writing, and PDB export."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_manifest_path = output_dir / "predictions.jsonl"
    annotation_manifest_path = output_dir / "annotations.jsonl"
    manifest = PredictionManifest(prediction_manifest_path)
    pending_ids = set(manifest.pending(record.sequence_id for record in records))
    worker = PredictionWorker(lambda: MockPredictor(), device="cpu", max_tokens=4096)
    predictions = worker.predict([record for record in records if record.sequence_id in pending_ids])
    for prediction in predictions:
        manifest.append(prediction)
    successful = len([entry for entry in manifest.entries().values() if entry.status is PredictionStatus.SUCCESS])

    structures = MockPredictor().predict_batch(records, "cpu")
    exported = []
    for record in records:
        path = output_dir / f"{record.sequence_id}.pdb"
        write_pdb(structures[record.sequence_id], path)
        exported.append(path)
    backbone = np.array([structures[record.sequence_id].coordinates for record in records], dtype=float)[:, :, None, :]
    backbone = np.repeat(backbone, 3, axis=2)

    def fixture_backend(array):
        return np.array([["C"] * array.shape[1]], dtype=object)

    annotations = annotate_backbone_batch(tuple(record.sequence_id for record in records), backbone, backend=fixture_backend)
    annotation_manifest = AnnotationManifest(annotation_manifest_path)
    for annotation in annotations:
        annotation_manifest.append(annotation)
    return FixturePipelineResult(prediction_manifest_path, annotation_manifest_path, tuple(exported), successful)
