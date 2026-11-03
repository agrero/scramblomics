"""Public API for the protein-scramble rewrite."""

from .errors import ProcessingError, ProteinScrambleError, ValidationError
from .models import (
    MotifResult,
    PredictionManifestEntry,
    PredictionStatus,
    SecondaryStructureRecord,
    SequenceRecord,
    SequenceTrajectory,
    StructureRecord,
    TrajectoryStatus,
)
from .distance import hamming_distance, hamming_distance_batch, hamming_distance_matrix
from .scramble import scramble_sequence
from .sequence_io import read_fasta, read_parquet, read_tsv, write_fasta, write_tsv
from .trajectory import find_trajectory
from .manifest import PredictionManifest
from .prediction import (
    ESMFoldPredictor,
    ESMFoldSettings,
    GPUWorkerPool,
    LengthAwareBatcher,
    MockPredictor,
    PredictionBatch,
    PredictionWorker,
    load_esmfold_model,
)

__all__ = [
    "MotifResult",
    "PredictionBatch",
    "PredictionManifest",
    "PredictionManifestEntry",
    "PredictionStatus",
    "PredictionWorker",
    "ProcessingError",
    "ProteinScrambleError",
    "SecondaryStructureRecord",
    "SequenceRecord",
    "SequenceTrajectory",
    "StructureRecord",
    "TrajectoryStatus",
    "ValidationError",
    "find_trajectory",
    "hamming_distance",
    "hamming_distance_batch",
    "hamming_distance_matrix",
    "read_fasta",
    "read_parquet",
    "read_tsv",
    "scramble_sequence",
    "ESMFoldPredictor",
    "ESMFoldSettings",
    "GPUWorkerPool",
    "LengthAwareBatcher",
    "MockPredictor",
    "load_esmfold_model",
    "write_fasta",
    "write_tsv",
]
