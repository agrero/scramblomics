"""Length-aware ESMFold prediction and persistent worker boundaries."""

from dataclasses import dataclass
import multiprocessing as mp
from queue import Empty
import time
from time import perf_counter
from typing import Callable, Mapping, Protocol

from .errors import ProcessingError
from .models import PredictionManifestEntry, PredictionStatus, SequenceRecord, StructureRecord

@dataclass(frozen=True, slots=True)
class PredictionBatch:
    """A batch whose estimated token count does not exceed its budget."""

    records: tuple[SequenceRecord, ...]
    token_count: int


class BatchPredictor(Protocol):
    """Interface implemented by ESMFold and test predictors."""

    def predict_batch(self, records: tuple[SequenceRecord, ...], device: str) -> Mapping[str, StructureRecord]: ...


@dataclass(frozen=True, slots=True)
class ESMFoldSettings:
    """Reproducibility settings for one ESMFold worker replica."""

    model_name: str = "facebook/esmfold_v1"
    cache_dir: str | None = None
    num_recycles: int | None = None
    chunk_size: int | None = None
    precision: str = "float32"
    revision: str | None = None

    def __post_init__(self) -> None:
        if self.precision != "float32":
            raise ValueError(
                "Transformers 4.48.3 ESMFold requires float32 here; FP16 failed in pTM computation"
            )

    def as_dict(self) -> dict[str, object]:
        """Return JSON-compatible settings for prediction manifests."""

        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "cache_dir": self.cache_dir,
            "num_recycles": self.num_recycles,
            "chunk_size": self.chunk_size,
            "precision": self.precision,
        }


def load_esmfold_model(settings: ESMFoldSettings, *, device: str) -> tuple[object, object]:
    """Load and cache one Hugging Face ESMFold model/tokenizer pair.

    Torch and transformers are imported only when this function is called.
    Model weights are cached by ``cache_dir`` and moved to the requested device
    once, making this suitable for one invocation per persistent GPU worker.
    """

    try:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding
    except ImportError as exc:
        raise RuntimeError("ESMFold loading requires torch and transformers") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        settings.model_name, cache_dir=settings.cache_dir, revision=settings.revision
    )
    model = EsmForProteinFolding.from_pretrained(
        settings.model_name, cache_dir=settings.cache_dir, revision=settings.revision
    )
    
    device = torch.device(
        f"cuda:{device}" if str(device).isdigit() else device        
    )

    model.eval().to(device)
    if settings.chunk_size is not None and hasattr(model, "set_chunk_size"):
        model.set_chunk_size(settings.chunk_size)
    return model, tokenizer


class LengthAwareBatcher:
    """Group sequences by length under a token budget."""

    def __init__(self, max_tokens: int, *, token_overhead: int = 0) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.token_overhead = token_overhead

    def batches(self, records: list[SequenceRecord] | tuple[SequenceRecord, ...]) -> tuple[PredictionBatch, ...]:
        """Return length-bucketed batches while retaining every input record."""

        ordered = sorted(enumerate(records), key=lambda pair: (-len(pair[1].sequence), pair[0]))
        batches: list[PredictionBatch] = []
        current: list[SequenceRecord] = []
        current_tokens = 0
        for _, record in ordered:
            tokens = len(record.sequence) + self.token_overhead
            if current and current_tokens + tokens > self.max_tokens:
                batches.append(PredictionBatch(tuple(current), current_tokens))
                current, current_tokens = [], 0
            if not current and tokens > self.max_tokens:
                batches.append(PredictionBatch((record,), tokens))
                continue
            current.append(record)
            current_tokens += tokens
        if current:
            batches.append(PredictionBatch(tuple(current), current_tokens))
        return tuple(batches)


class MockPredictor:
    """CPU-only predictor used for tests and pipeline smoke checks."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def predict_batch(self, records: tuple[SequenceRecord, ...], device: str) -> Mapping[str, StructureRecord]:
        self.calls.append((device, tuple(record.sequence_id for record in records)))
        return {
            record.sequence_id: StructureRecord(
                structure_id=f"{record.sequence_id}.mock",
                sequence_id=record.sequence_id,
                coordinates=tuple((float(index), 0.0, 0.0) for index in range(len(record.sequence))),
                atom_names=("CA",) * len(record.sequence),
                residue_names=("UNK",) * len(record.sequence),
                residue_indices=tuple(range(1, len(record.sequence) + 1)),
                chain_ids=("A",) * len(record.sequence),
                plddt=(90.0,) * len(record.sequence),
                metadata={"backend": "mock"},
            )
            for record in records
        }


class PredictionWorker:
    """Load one model instance and process batches with OOM recovery."""

    def __init__(
        self,
        predictor_factory: Callable[[], BatchPredictor],
        *,
        device: str,
        max_tokens: int,
        model_settings: Mapping[str, object] | None = None,
    ) -> None:
        self.device = device
        self.batcher = LengthAwareBatcher(max_tokens)
        self.model_settings = dict(model_settings or {})
        self.predictor = predictor_factory()

    def predict(self, records: list[SequenceRecord] | tuple[SequenceRecord, ...]) -> tuple[PredictionManifestEntry, ...]:
        """Predict records, splitting OOM batches and retaining per-record failures."""

        return self.predict_with_structures(records)[0]

    def predict_with_structures(
        self, records: list[SequenceRecord] | tuple[SequenceRecord, ...]
    ) -> tuple[tuple[PredictionManifestEntry, ...], dict[str, StructureRecord]]:
        """Return prediction entries together with successful in-memory structures."""

        results: dict[str, PredictionManifestEntry] = {}
        structures: dict[str, StructureRecord] = {}
        for batch in self.batcher.batches(records):
            self._predict_batch(batch.records, results, structures)
        ordered = tuple(results[record.sequence_id] for record in records)
        return ordered, structures

    def _predict_batch(
        self,
        records: tuple[SequenceRecord, ...],
        results: dict[str, PredictionManifestEntry],
        structures_out: dict[str, StructureRecord],
    ) -> None:
        started = perf_counter()
        try:
            structures = self.predictor.predict_batch(records, self.device)
        except Exception as exc:
            if (
                isinstance(exc, RuntimeError)
                and "out of memory" in str(exc).lower()
                and len(records) > 1
            ):
                midpoint = len(records) // 2
                self._predict_batch(records[:midpoint], results, structures_out)
                self._predict_batch(records[midpoint:], results, structures_out)
                return

            for record in records:
                results[record.sequence_id] = PredictionManifestEntry(
                    record.sequence_id,
                    PredictionStatus.FAILURE,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    attempts=1,
                    metadata={"device": self.device, **self.model_settings},
                )
            return
        runtime = perf_counter() - started
        for record in records:
            if record.sequence_id not in structures:
                results[record.sequence_id] = PredictionManifestEntry(
                    record.sequence_id,
                    PredictionStatus.FAILURE,
                    error_type="MissingPrediction",
                    error_message="predictor returned no structure",
                    metadata={"device": self.device, **self.model_settings},
                )
            else:
                structures_out[record.sequence_id] = structures[record.sequence_id]
                results[record.sequence_id] = PredictionManifestEntry(
                    record.sequence_id,
                    PredictionStatus.SUCCESS,
                    output_path=f"{record.sequence_id}.zarr",
                    metadata={"device": self.device, "runtime_seconds": runtime, **self.model_settings},
                )


class ESMFoldPredictor:
    """Adapter boundary for a loaded ESMFold model.

    The callable loader is injected so importing this module never imports
    torch or downloads model weights. A production loader should load once per
    worker and return an object exposing ``infer`` or an equivalent batch API.
    """

    def __init__(
        self,
        model_loader: Callable[[], object] | None = None,
        *,
        device: str,
        tokenizer: object | None = None,
        num_recycles: int | None = None,
        model_settings: Mapping[str, object] | None = None,
    ) -> None:
        self.device = device
        if model_loader is None:
            raise ValueError("model_loader is required; use from_pretrained for the standard loader")
        loaded = model_loader()
        if isinstance(loaded, tuple) and len(loaded) == 2:
            self.model, self.tokenizer = loaded
        else:
            self.model, self.tokenizer = loaded, tokenizer
        self.num_recycles = num_recycles
        self.model_settings = dict(model_settings or {})

    @classmethod
    def from_pretrained(cls, settings: ESMFoldSettings, *, device: str) -> "ESMFoldPredictor":
        """Construct a predictor using the standard cached Hugging Face loader."""

        return cls(
            lambda: load_esmfold_model(settings, device=device),
            device=device,
            num_recycles=settings.num_recycles,
            model_settings=settings.as_dict(),
        )

    def predict_batch(self, records: tuple[SequenceRecord, ...], device: str) -> Mapping[str, StructureRecord]:
        """Run the injected model adapter; concrete tensor conversion is backend-specific."""

        if hasattr(self.model, "predict_batch"):
            return self.model.predict_batch(records, device)
        if self.tokenizer is None:
            raise ProcessingError("loaded ESMFold model needs a tokenizer", record_id=records[0].sequence_id)
        try:
            import torch
        except ImportError as exc:
            raise ProcessingError("ESMFold inference requires torch", record_id=records[0].sequence_id) from exc
        tokens = self.tokenizer(
            [record.sequence for record in records],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.inference_mode():
            output = self.model(**tokens, num_recycles=self.num_recycles)
        return _structures_from_esmfold_output(records, output, model_metadata=self.model_settings)


_THREE_LETTER = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR", "X": "UNK",
}
_ATOM37_NAMES = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD",
    "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2",
    "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH",
    "CZ", "CZ2", "CZ3", "NZ", "OXT",
)


def _output_value(output: object, name: str) -> object:
    """Read a field from a model output dataclass or mapping."""

    if isinstance(output, Mapping):
        return output[name]
    return getattr(output, name)


def _final_structure_positions(positions):
    """Select the final ESMFold structure-module iteration.

    Transformers 4.48.3 stacks structure-module iterations first, yielding
    ``(iterations, batch, residues, atom14, xyz)``.
    """

    if positions.ndim == 5:
        positions = positions[-1]
    if positions.ndim != 4 or positions.shape[-1] != 3:
        raise ProcessingError("unexpected ESMFold position tensor shape")
    return positions


def _structures_from_esmfold_output(
    records: tuple[SequenceRecord, ...], output: object, *, model_metadata: Mapping[str, object] | None = None
) -> dict[str, StructureRecord]:
    """Convert final ESMFold atom14 positions into packed atom37 records.

    The version-pinned Hugging Face output represents coordinates as atom14
    and supplies an atom37-to-atom14 mapping and atom37 existence mask. Those
    are used to produce named, valid heavy atoms only; padded atom slots are
    removed from the domain record rather than treated as coordinates.
    """

    positions = _final_structure_positions(_output_value(output, "positions"))
    try:
        atom37_to_atom14 = _output_value(output, "residx_atom37_to_atom14")
        atom37_exists = _output_value(output, "atom37_atom_exists")
    except (AttributeError, KeyError) as exc:
        raise ProcessingError("ESMFold output is missing atom37 mapping or existence mask") from exc
    if atom37_to_atom14.ndim != 3 or atom37_exists.ndim != 3:
        raise ProcessingError("unexpected ESMFold atom mapping or mask tensor shape")
    if atom37_to_atom14.shape != atom37_exists.shape:
        raise ProcessingError("ESMFold atom mapping and mask shapes do not match")
    if positions.shape[:2] != atom37_to_atom14.shape[:2] or positions.shape[0] != len(records):
        raise ProcessingError("ESMFold atom output batch/length does not match sequences")
    if atom37_to_atom14.shape[-1] != 37 or positions.shape[-2] != 14:
        raise ProcessingError("unexpected ESMFold atom14/atom37 dimensions")
    plddt = _output_value(output, "plddt") if (hasattr(output, "plddt") or isinstance(output, Mapping) and "plddt" in output) else None
    ptm = _output_value(output, "ptm") if (hasattr(output, "ptm") or isinstance(output, Mapping) and "ptm" in output) else None
    structures = {}
    for index, record in enumerate(records):
        length = len(record.sequence)
        if positions.shape[1] < length or atom37_to_atom14.shape[1] < length:
            raise ProcessingError("ESMFold output length does not match sequence", record_id=record.sequence_id)
        atom_map = atom37_to_atom14[index, :length].long()
        exists = atom37_exists[index, :length].bool()
        residue_positions = positions[index, :length]
        expanded = residue_positions.gather(1, atom_map.unsqueeze(-1).expand(-1, -1, 3))
        exists_cpu = exists.detach().cpu()
        valid_residue_atom_indices = exists_cpu.nonzero(as_tuple=False).tolist()
        valid_coordinates = expanded.detach().float().cpu()[exists_cpu].tolist()
        coordinates = tuple(tuple(float(value) for value in xyz) for xyz in valid_coordinates)
        atom_names = tuple(_ATOM37_NAMES[atom_index] for _, atom_index in valid_residue_atom_indices)
        residue_names = tuple(
            _THREE_LETTER.get(record.sequence[residue_index], "UNK")
            for residue_index, _ in valid_residue_atom_indices
        )
        residue_indices = tuple(residue_index + 1 for residue_index, _ in valid_residue_atom_indices)
        chain_ids = ("A",) * len(valid_residue_atom_indices)

        confidence = ()
        if plddt is not None:
            if plddt.ndim == 3:
                ca_scores = plddt[index, :length, 1].detach().float().cpu()
            elif plddt.ndim == 2:
                ca_scores = plddt[index, :length].detach().float().cpu()
            else:
                raise ProcessingError("unexpected ESMFold pLDDT tensor shape", record_id=record.sequence_id)
            scale = 100.0 if ca_scores.max().item() <= 1.0 else 1.0
            confidence = tuple((ca_scores * scale).tolist())
        score = None
        if ptm is not None:
            value = ptm[index] if getattr(ptm, "ndim", 0) else ptm
            score = float(value.detach().cpu().item() if hasattr(value, "detach") else value)
        structures[record.sequence_id] = StructureRecord(
            structure_id=record.sequence_id,
            sequence_id=record.sequence_id,
            coordinates=coordinates,
            atom_names=atom_names,
            residue_names=residue_names,
            residue_indices=residue_indices,
            chain_ids=chain_ids,
            plddt=confidence,
            ptm=score,
            metadata={
                "backend": "esmfold",
                "atom_representation": "atom37",
                "padded_atoms_removed": True,
                **dict(model_metadata or {}),
            },
        )
    return structures


def _gpu_worker_loop(device, predictor_factory, max_tokens, model_settings, input_queue, output_queue):
    """Process target that loads one predictor and serves many tasks."""

    worker = PredictionWorker(
        lambda: predictor_factory(device),
        device=device,
        max_tokens=max_tokens,
        model_settings=model_settings,
    )
    while True:
        task = input_queue.get()
        if task is None:
            return
        task_id, records = task
        try:
            entries, structures = worker.predict_with_structures(records)
            output_queue.put((task_id, entries, structures))
        except Exception as exc:  # process boundary must return task context
            output_queue.put((task_id, tuple(PredictionManifestEntry(
                record.sequence_id,
                PredictionStatus.FAILURE,
                error_type=type(exc).__name__,
                error_message=str(exc),
                metadata={"device": device, **model_settings},
            ) for record in records), {}))


class GPUWorkerPool:
    """Persistent one-process-per-device prediction pool.

    ``predictor_factory`` must be pickleable and accept a device string. Each
    child process calls it once, then handles multiple tasks until ``close``.
    """

    def __init__(self, devices: tuple[str, ...], predictor_factory: Callable[[str], BatchPredictor], *, max_tokens: int, model_settings: Mapping[str, object] | None = None) -> None:
        if not devices:
            raise ValueError("at least one device is required")
        self.context = mp.get_context("spawn")
        self.output_queue = self.context.Queue()
        self.input_queues = [self.context.Queue() for _ in devices]
        self.processes = []
        settings = dict(model_settings or {})
        for device, input_queue in zip(devices, self.input_queues):
            process = self.context.Process(target=_gpu_worker_loop, args=(device, predictor_factory, max_tokens, settings, input_queue, self.output_queue))
            process.start()
            self.processes.append(process)
        self._next_worker = 0
        self._task_id = 0

    def predict(self, records: list[SequenceRecord] | tuple[SequenceRecord, ...]) -> tuple[PredictionManifestEntry, ...]:
        """Distribute tasks round-robin and return entries in input order."""

        return self.predict_with_structures(records)[0]

    def predict_with_structures(
        self,
        records: list[SequenceRecord] | tuple[SequenceRecord, ...],
        *,
        timeout_seconds: float | None = None,
    ) -> tuple[tuple[PredictionManifestEntry, ...], dict[str, StructureRecord]]:
        """Distribute tasks and return entries plus successful structure records."""

        if not records:
            return (), {}
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        shards = [tuple(records[index::len(self.input_queues)]) for index in range(len(self.input_queues))]
        task_ids = []
        for worker_index, shard in enumerate(shards):
            if not shard:
                continue
            task_id = self._task_id
            self._task_id += 1
            task_ids.append(task_id)
            self.input_queues[worker_index].put((task_id, shard))
        returned: dict[str, PredictionManifestEntry] = {}
        structures: dict[str, StructureRecord] = {}
        for _ in task_ids:
            while True:
                timeout = 1.0 if deadline is None else min(1.0, max(0.0, deadline - time.monotonic()))
                if deadline is not None and timeout <= 0:
                    self._terminate_workers()
                    raise TimeoutError("prediction batch exceeded its remaining job time")
                try:
                    message = self.output_queue.get(timeout=timeout)
                    break
                except Empty:
                    dead = [process for process in self.processes if not process.is_alive()]
                    if dead:
                        details = ", ".join(f"pid={process.pid}, exitcode={process.exitcode}" for process in dead)
                        self._terminate_workers()
                        raise RuntimeError(f"GPU prediction worker exited before returning its task ({details})")
            task_id, results, batch_structures = message
            if task_id not in task_ids:
                raise RuntimeError("GPU worker returned an unexpected task")
            returned.update({result.record_id: result for result in results})
            structures.update(batch_structures)
        return tuple(returned[record.sequence_id] for record in records), structures

    def close(self) -> None:
        """Stop child workers and release their queues."""

        for queue in self.input_queues:
            queue.put(None)
        for process in self.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        self.output_queue.close()
        for queue in self.input_queues:
            queue.close()

    def _terminate_workers(self) -> None:
        """Stop workers after a timeout or worker failure without blocking."""

        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=5)

    def __enter__(self) -> "GPUWorkerPool":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
