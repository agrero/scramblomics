"""Direct pydssp-compatible secondary-structure annotation."""

import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .errors import ValidationError
from .models import SecondaryStructureRecord


def backbone_to_pydssp_shape(backbone: np.ndarray) -> np.ndarray:
    """Normalize backbone coordinates to ``(batch, residues, atoms, 3)``.

    A single structure may be supplied as ``(residues, atoms, 3)``. At least
    three backbone atoms (N, CA, C) are required; additional atoms are retained
    for a backend that needs them.
    """

    array = np.asarray(backbone, dtype=float)
    if array.ndim == 3:
        array = array[None, ...]
    if array.ndim != 4 or array.shape[-1] != 3 or array.shape[2] < 3:
        raise ValidationError("must have shape (batch, residues, atoms>=3, 3)", field="backbone")
    if not np.isfinite(array).all():
        raise ValidationError("contains non-finite coordinates", field="backbone")
    return array


def _default_backend(coordinates: np.ndarray) -> np.ndarray:
    try:
        import pydssp
    except ImportError as exc:
        raise RuntimeError("pydssp is required for secondary-structure assignment") from exc
    if hasattr(pydssp, "assign"):  # pydssp API
        return np.asarray(pydssp.assign(coordinates))
    raise RuntimeError("installed pydssp does not expose assign")


def annotate_backbone_batch(
    structure_ids: Iterable[str],
    backbone: np.ndarray,
    *,
    backend: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[SecondaryStructureRecord, ...]:
    """Assign labels for each structure, retaining IDs and isolating failures.

    The backend should return one label string per residue, using pydssp's
    ``H/G/I/B/E/T/C/S/-`` alphabet. A malformed individual structure raises a
    validation error before any partial result is returned.
    """

    ids = tuple(structure_ids)
    array = backbone_to_pydssp_shape(backbone)
    if len(ids) != len(array):
        raise ValidationError("must match backbone batch size", field="structure_ids")
    assign = backend or _default_backend
    records = []
    for structure_id, coordinates in zip(ids, array):
        labels = assign(coordinates[None, ...])
        labels = _labels_from_backend(labels)
        if len(labels) != len(coordinates):
            raise ValidationError("label count must equal residue count", field="labels")
        records.append(SecondaryStructureRecord(structure_id, labels, provider="pydssp"))
    return tuple(records)


def _labels_from_backend(labels: np.ndarray) -> str:
    labels = np.asarray(labels)
    if labels.ndim > 1:
        labels = labels.reshape(-1)
    if labels.dtype.kind in "OUS":
        return "".join(str(value) for value in labels)
    mapping = np.array(list("HGIBETCS-"))
    if labels.size and (labels.min() < 0 or labels.max() >= len(mapping)):
        raise ValidationError("contains unsupported numeric labels", field="labels")
    return "".join(mapping[labels.astype(int)])


def secondary_structure_counts(record: SecondaryStructureRecord) -> dict[str, int]:
    """Count helix, sheet, turn, and coil/disorder labels."""

    return {
        "helix": sum(label in "HGI" for label in record.labels),
        "sheet": sum(label in "BE" for label in record.labels),
        "turn": sum(label == "T" for label in record.labels),
        "coil_disorder": sum(label in "CS-" for label in record.labels),
    }


class AnnotationManifest:
    """JSON-lines manifest for resumable secondary-structure annotation."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def completed(self) -> set[str]:
        """Return IDs whose annotation was recorded successfully."""

        if not self.path.exists():
            return set()
        return {
            item["structure_id"]
            for item in (json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line)
            if item.get("status") == "success"
        }

    def append(self, record: SecondaryStructureRecord) -> None:
        """Append one successful annotation without duplicating completed IDs."""

        if record.sequence_id in self.completed():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"structure_id": record.sequence_id, "status": "success", "labels": record.labels, "provider": record.provider}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
