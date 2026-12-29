"""Small, dependency-light records defining the rewrite's data contracts."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .errors import ValidationError

_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYX")
_SECONDARY_STRUCTURE_LABELS = frozenset("HGIBETCS-")


def _text(value: Any, field_name: str) -> str:
    """Validate and return a required non-empty text field."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("must be a non-empty string", field=field_name)
    return value


def _tuple(value: Any, field_name: str) -> tuple:
    """Normalize an iterable field to a tuple while rejecting text scalars."""
    if isinstance(value, (str, bytes)):
        raise ValidationError("must be a sequence", field=field_name)
    try:
        return tuple(value)
    except TypeError as exc:
        raise ValidationError("must be a sequence", field=field_name) from exc


class PredictionStatus(str, Enum):
    """Lifecycle states recorded for an individual structure prediction."""

    PENDING = "pending"
    SUCCESS = "success"
    FAILURE = "failure"


class TrajectoryStatus(str, Enum):
    """Lifecycle states for a sequence-space trajectory."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class SequenceRecord:
    """Validated protein sequence and its provenance metadata.

    Residues are normalized to uppercase and restricted to the standard
    one-letter alphabet plus ``X`` for an unknown residue.
    """

    sequence_id: str
    sequence: str
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    parent_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequence_id", _text(self.sequence_id, "sequence_id"))
        sequence = _text(self.sequence, "sequence").upper()
        invalid = sorted(set(sequence) - _AMINO_ACIDS)
        if invalid:
            raise ValidationError(
                f"contains invalid residue symbols: {', '.join(invalid)}",
                field="sequence",
            )
        object.__setattr__(self, "sequence", sequence)


@dataclass(frozen=True, slots=True)
class StructureRecord:
    """Lossless in-memory structure coordinates and per-atom metadata.

    Coordinate rows and atom/residue metadata must have matching lengths.
    Optional pLDDT values are represented once per unique chain/residue pair.
    """

    structure_id: str
    sequence_id: str
    coordinates: tuple
    atom_names: tuple[str, ...]
    residue_names: tuple[str, ...]
    residue_indices: tuple[int, ...]
    chain_ids: tuple[str, ...]
    plddt: tuple[float, ...] = ()
    ptm: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "structure_id", _text(self.structure_id, "structure_id"))
        object.__setattr__(self, "sequence_id", _text(self.sequence_id, "sequence_id"))
        coordinates = _tuple(self.coordinates, "coordinates")
        if not coordinates or any(len(atom) != 3 for atom in coordinates):
            raise ValidationError("must have shape (n_atoms, 3)", field="coordinates")
        object.__setattr__(self, "coordinates", tuple(tuple(float(x) for x in atom) for atom in coordinates))
        fields = ("atom_names", "residue_names", "residue_indices", "chain_ids")
        values = tuple(_tuple(getattr(self, name), name) for name in fields)
        lengths = {len(value) for value in values}
        if len(lengths) != 1 or len(values[0]) != len(coordinates):
            raise ValidationError(
                "atom and residue metadata must match coordinate count",
                field="atom_names",
            )
        for name, value in zip(fields, values):
            object.__setattr__(self, name, value)
        plddt = tuple(float(value) for value in _tuple(self.plddt, "plddt"))
        if plddt and len(plddt) != len(self.residue_keys):
            raise ValidationError("must contain one value per residue", field="plddt")
        if any(not 0 <= value <= 100 for value in plddt):
            raise ValidationError("values must be between 0 and 100", field="plddt")
        object.__setattr__(self, "plddt", plddt)
        if self.ptm is not None and not 0 <= self.ptm <= 1:
            raise ValidationError("must be between 0 and 1", field="ptm")

    @property
    def residue_keys(self) -> tuple[tuple[str, int], ...]:
        """Return unique residue identities in their original atom order."""
        return tuple(dict.fromkeys(zip(self.chain_ids, self.residue_indices)))

    def _atoms_by_residue(self) -> dict[tuple[str, int], dict[str, tuple[float, float, float]]]:
        atoms: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = {}
        for coordinate, atom_name, chain_id, residue_index in zip(
            self.coordinates, self.atom_names, self.chain_ids, self.residue_indices
        ):
            atoms.setdefault((chain_id, residue_index), {})[atom_name] = coordinate
        return atoms

    @property
    def ca_coordinates(self) -> tuple[tuple[float, float, float], ...]:
        """Return one CA coordinate per residue in residue order."""

        atoms = self._atoms_by_residue()
        missing = [key for key in self.residue_keys if "CA" not in atoms[key]]
        if missing:
            raise ValidationError(f"missing CA atom for residues: {missing}", field="coordinates")
        return tuple(atoms[key]["CA"] for key in self.residue_keys)

    @property
    def backbone_coordinates(self) -> tuple[tuple[tuple[float, float, float], ...], ...]:
        """Return N, CA, C, and O coordinates for each residue in that order."""

        atom_order = ("N", "CA", "C", "O")
        atoms = self._atoms_by_residue()
        missing = [
            (key, atom_name)
            for key in self.residue_keys
            for atom_name in atom_order
            if atom_name not in atoms[key]
        ]
        if missing:
            raise ValidationError(f"missing backbone atoms: {missing}", field="coordinates")
        return tuple(tuple(atoms[key][atom_name] for atom_name in atom_order) for key in self.residue_keys)


@dataclass(frozen=True, slots=True)
class SequenceTrajectory:
    """Ordered path through sequence space and its target-distance trace."""

    start_id: str
    target_id: str
    path: tuple[str, ...]
    distances_to_target: tuple[float, ...]
    status: TrajectoryStatus = TrajectoryStatus.COMPLETE
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, TrajectoryStatus):
            object.__setattr__(self, "status", TrajectoryStatus(self.status))
        path = tuple(_text(item, "path") for item in _tuple(self.path, "path"))
        distances = tuple(float(item) for item in _tuple(self.distances_to_target, "distances_to_target"))
        if not path or path[0] != self.start_id or len(path) != len(distances):
            raise ValidationError("must start at start_id and align with distances", field="path")
        if path[-1] != self.target_id and self.status is TrajectoryStatus.COMPLETE:
            raise ValidationError("complete trajectory must end at target_id", field="path")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "distances_to_target", distances)


@dataclass(frozen=True, slots=True)
class PredictionManifestEntry:
    """Resumable status record for one structure-prediction request."""

    record_id: str
    status: PredictionStatus
    output_path: str | None = None
    attempts: int = 0
    error_type: str | None = None
    error_message: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_id", _text(self.record_id, "record_id"))
        if not isinstance(self.status, PredictionStatus):
            object.__setattr__(self, "status", PredictionStatus(self.status))
        if self.attempts < 0:
            raise ValidationError("must be non-negative", field="attempts")
        if self.status is PredictionStatus.SUCCESS and not self.output_path:
            raise ValidationError("is required for successful predictions", field="output_path")
        if self.status is PredictionStatus.FAILURE and not self.error_message:
            raise ValidationError("is required for failed predictions", field="error_message")


@dataclass(frozen=True, slots=True)
class SecondaryStructureRecord:
    """Per-residue secondary-structure labels produced by pydssp."""

    sequence_id: str
    labels: str
    provider: str = "pydssp"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequence_id", _text(self.sequence_id, "sequence_id"))
        labels = _text(self.labels, "labels")
        invalid = sorted(set(labels) - _SECONDARY_STRUCTURE_LABELS)
        if invalid:
            raise ValidationError(f"contains invalid labels: {', '.join(invalid)}", field="labels")
        object.__setattr__(self, "labels", labels)

    @property
    def residue_count(self) -> int:
        """Return the number of annotated residues."""
        return len(self.labels)


@dataclass(frozen=True, slots=True)
class MotifResult:
    """A motif match summary over one or more sequence records."""

    motif: str
    start_position: int
    matching_sequence_ids: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "motif", _text(self.motif, "motif").upper())
        if self.start_position < 0:
            raise ValidationError("must be non-negative", field="start_position")
        object.__setattr__(
            self,
            "matching_sequence_ids",
            tuple(_text(item, "matching_sequence_ids") for item in self.matching_sequence_ids),
        )
