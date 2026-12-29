"""Lossless Zarr coordinate storage with compact variable-length indexing."""

import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .errors import ProcessingError
from .models import StructureRecord


class ZarrStructureStore:
    """Store structure coordinates in a Zarr group using offsets.

    The coordinate array is a single float32 ``(n_atoms_total, 3)`` dataset;
    ``offsets`` identifies each structure's slice. Structure metadata is kept
    in a small JSON index next to the Zarr group so coordinate reads remain
    selective. The ``zarr`` dependency is imported only when the store opens.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            import zarr
        except ImportError as exc:
            raise RuntimeError("Zarr storage requires the zarr package") from exc
        self.zarr = zarr

    def write(self, records: Iterable[StructureRecord]) -> None:
        """Write records, replacing the selected store with float32 coordinates."""

        records = tuple(records)
        self.path.mkdir(parents=True, exist_ok=True)
        group = self.zarr.open_group(str(self.path), mode="w")
        coordinates = [coordinate for record in records for coordinate in record.coordinates]
        offsets = [0]
        for record in records:
            offsets.append(offsets[-1] + len(record.coordinates))
        coordinate_data = np.asarray(coordinates, dtype="float32").reshape((-1, 3))
        coordinate_chunks = (max(1, min(len(coordinate_data), 1024)), 3)
        if hasattr(group, "create_array"):
            group.create_array("coordinates", data=coordinate_data, chunks=coordinate_chunks, overwrite=True)
            group.create_array("offsets", data=np.asarray(offsets, dtype="int64"), chunks=(max(1, min(len(offsets), 4096)),), overwrite=True)
        else:  # zarr 2 compatibility
            group.create_dataset("coordinates", data=coordinate_data, dtype="f4", chunks=coordinate_chunks)
            group.create_dataset("offsets", data=offsets, dtype="i8", chunks=(max(1, min(len(offsets), 4096)),))
        (self.path / "index.json").write_text(
            json.dumps([_metadata(record) for record in records], sort_keys=True), encoding="utf-8"
        )

    def ids(self) -> tuple[str, ...]:
        """Return structure IDs in stored order."""

        return tuple(item["structure_id"] for item in self._index())

    def read_batch(self, structure_ids: Iterable[str]) -> dict[str, tuple[tuple[float, float, float], ...]]:
        """Read only requested coordinate slices into memory."""

        index = {item["structure_id"]: position for position, item in enumerate(self._index())}
        group = self.zarr.open_group(str(self.path), mode="r")
        offsets = group["offsets"]
        coordinates = group["coordinates"]
        result = {}
        for structure_id in structure_ids:
            if structure_id not in index:
                raise KeyError(structure_id)
            position = index[structure_id]
            start, end = int(offsets[position]), int(offsets[position + 1])
            result[structure_id] = tuple(tuple(float(value) for value in row) for row in coordinates[start:end])
        return result

    def _index(self) -> list[dict]:
        index_path = self.path / "index.json"
        if not index_path.exists():
            raise ProcessingError("Zarr store is missing index.json")
        return json.loads(index_path.read_text(encoding="utf-8"))


def _metadata(record: StructureRecord) -> dict:
    return {
        "structure_id": record.structure_id,
        "sequence_id": record.sequence_id,
        "atom_names": list(record.atom_names),
        "residue_names": list(record.residue_names),
        "residue_indices": list(record.residue_indices),
        "chain_ids": list(record.chain_ids),
        "plddt": list(record.plddt),
        "ptm": record.ptm,
        "metadata": dict(record.metadata),
    }


class ZarrStructureShard:
    """Append and selectively read many structures in one job-owned Zarr shard.

    Coordinates are stored in one chunked float32 array, with an offsets array
    and one JSONL metadata index for the whole shard. The index row is the
    append commit record: reopening truncates coordinate/offset tails that were
    written before an interrupted metadata append. One writer owns a shard;
    this class does not provide multi-writer synchronization.
    """

    def __init__(self, path: str | Path, *, mode: str = "a", coordinate_chunk_atoms: int = 8192) -> None:
        if mode not in {"a", "r"}:
            raise ValueError("mode must be 'a' or 'r'")
        if coordinate_chunk_atoms < 1:
            raise ValueError("coordinate_chunk_atoms must be positive")
        self.path = Path(path)
        self.mode = mode
        try:
            import zarr
        except ImportError as exc:
            raise RuntimeError("Zarr storage requires the zarr package") from exc
        if mode == "a":
            self.path.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.zarr = zarr
        self.group = zarr.open_group(str(self.path), mode=mode)
        self.index_path = self.path / "index.jsonl"
        self.coordinate_chunk_atoms = coordinate_chunk_atoms
        if mode == "a":
            self._initialize_or_recover()
        elif not self.index_path.exists():
            raise ProcessingError("Zarr shard is missing index.jsonl")

    def _initialize_or_recover(self) -> None:
        if "coordinates" not in self.group:
            self._create_array("coordinates", shape=(0, 3), chunks=(self.coordinate_chunk_atoms, 3), dtype="f4")
            self._create_array("offsets", data=np.asarray([0], dtype="int64"), chunks=(4096,))
            self._create_array("index_byte_offsets", data=np.asarray([0], dtype="int64"), chunks=(4096,))
        if not self.index_path.exists():
            self.index_path.touch()
        committed_rows, valid_end, ids, valid_index_offsets = self._scan_index(repair_trailing=True)
        if "offsets" not in self.group:
            raise ProcessingError("Zarr shard is missing offsets")
        offsets = self.group["offsets"]
        coordinates = self.group["coordinates"]
        expected_offsets = committed_rows + 1
        if int(offsets.shape[0]) < expected_offsets:
            raise ProcessingError("Zarr shard offsets end before the committed index")
        committed_atom_count = int(offsets[expected_offsets - 1])
        if int(coordinates.shape[0]) < committed_atom_count:
            raise ProcessingError("Zarr shard coordinates end before the committed index")
        if int(offsets.shape[0]) != expected_offsets:
            offsets.resize((expected_offsets,))
        if int(coordinates.shape[0]) != committed_atom_count:
            coordinates.resize((committed_atom_count, 3))
        if "index_byte_offsets" not in self.group:
            self._create_array("index_byte_offsets", data=np.asarray(valid_index_offsets, dtype="int64"), chunks=(4096,))
        else:
            index_byte_offsets = self.group["index_byte_offsets"]
            if int(index_byte_offsets.shape[0]) != expected_offsets:
                index_byte_offsets.resize((expected_offsets,))
            index_byte_offsets[:] = np.asarray(valid_index_offsets, dtype="int64")
        self._committed_rows = committed_rows
        self._committed_atoms = committed_atom_count
        self._ids = ids
        if valid_end != self.index_path.stat().st_size:
            with self.index_path.open("r+b") as handle:
                handle.truncate(valid_end)
                handle.flush()
                os.fsync(handle.fileno())

    def _create_array(self, name: str, *, data=None, shape=None, chunks=None, dtype=None) -> None:
        if hasattr(self.group, "create_array"):
            if data is not None:
                self.group.create_array(name, data=data, chunks=chunks, overwrite=False)
            else:
                self.group.create_array(name, shape=shape, chunks=chunks, dtype=dtype, overwrite=False)
        elif data is not None:  # Zarr 2 compatibility
            self.group.create_dataset(name, data=data, chunks=chunks, overwrite=False)
        else:
            self.group.create_dataset(name, shape=shape, chunks=chunks, dtype=dtype, overwrite=False)

    def __enter__(self) -> "ZarrStructureShard":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        # Zarr's directory store has no persistent handle to close.
        return None

    def append(self, record: StructureRecord) -> int:
        """Commit one structure to this single-writer shard and return its row."""

        return self.append_many((record,))[0]

    def append_many(self, records: Iterable[StructureRecord]) -> tuple[int, ...]:
        """Commit a batch of structures with one durable metadata-index write."""

        if self.mode != "a":
            raise ProcessingError("cannot append to a read-only Zarr shard")
        records = tuple(records)
        if not records:
            return ()
        incoming_ids = [record.structure_id for record in records]
        if len(set(incoming_ids)) != len(incoming_ids):
            raise ProcessingError("structure batch contains duplicate IDs")
        existing = self._ids.intersection(incoming_ids)
        if existing:
            raise ProcessingError("structure ID already exists in shard", record_id=next(iter(existing)))
        first_row = self._committed_rows
        start = self._committed_atoms
        atom_counts = np.asarray([len(record.coordinates) for record in records], dtype="int64")
        cumulative_atoms = np.cumsum(atom_counts, dtype="int64")
        end = start + int(cumulative_atoms[-1])
        coordinates = self.group["coordinates"]
        offsets = self.group["offsets"]
        coordinates.resize((end, 3))
        coordinate_batch = np.concatenate(
            [np.asarray(record.coordinates, dtype="float32") for record in records], axis=0
        )
        coordinates[start:end, :] = coordinate_batch
        row_ends = first_row + np.arange(1, len(records) + 1, dtype="int64")
        offsets.resize((first_row + len(records) + 1,))
        offsets[row_ends] = start + cumulative_atoms
        lines = []
        line_lengths = []
        for relative_row, record in enumerate(records):
            metadata = _metadata(record)
            metadata["row"] = first_row + relative_row
            line = (json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            lines.append(line)
            line_lengths.append(len(line))
        payload = b"".join(lines)
        with self.index_path.open("ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            index_start = handle.tell() - len(payload)
        index_ends = index_start + np.cumsum(np.asarray(line_lengths, dtype="int64"))
        index_byte_offsets = self.group["index_byte_offsets"]
        index_byte_offsets.resize((first_row + len(records) + 1,))
        index_byte_offsets[row_ends] = index_ends
        self._committed_rows += len(records)
        self._committed_atoms = end
        self._ids.update(incoming_ids)
        return tuple(range(first_row, first_row + len(records)))

    def ids(self) -> tuple[str, ...]:
        """Return committed structure IDs in shard row order."""

        return tuple(entry["structure_id"] for entry in self._iter_index())

    def sequence_ids(self) -> tuple[str, ...]:
        """Return source sequence IDs in shard row order without reading coordinates."""

        return tuple(entry["sequence_id"] for entry in self._iter_index())

    def iter_index_entries(self) -> Iterator[dict]:
        """Iterate metadata rows without loading their coordinate ranges."""

        yield from self._iter_index()

    def read_batch(self, structure_ids: Iterable[str]) -> dict[str, StructureRecord]:
        """Read selected structures and their metadata from this shard."""

        requested = tuple(structure_ids)
        if not requested:
            return {}
        wanted = set(requested)
        metadata_by_id: dict[str, dict] = {}
        for entry in self._iter_index():
            if entry["structure_id"] in wanted:
                metadata_by_id[entry["structure_id"]] = entry
                if len(metadata_by_id) == len(wanted):
                    break
        missing = wanted - metadata_by_id.keys()
        if missing:
            raise KeyError(next(iter(missing)))
        rows = {int(entry["row"]): structure_id for structure_id, entry in metadata_by_id.items()}
        records_by_row = self.read_rows(rows)
        return {structure_id: records_by_row[row] for row, structure_id in rows.items()}

    def read_rows(self, rows: Iterable[int]) -> dict[int, StructureRecord]:
        """Read selected shard rows using the compact metadata byte index."""

        requested = tuple(dict.fromkeys(int(row) for row in rows))
        if any(row < 0 for row in requested):
            raise IndexError("shard rows must be non-negative")
        index_offsets = self.group["index_byte_offsets"]
        structure_offsets = self.group["offsets"]
        coordinates = self.group["coordinates"]
        result = {}
        with self.index_path.open("rb") as handle:
            for row in requested:
                if row + 1 >= index_offsets.shape[0]:
                    raise IndexError(row)
                start_byte, end_byte = int(index_offsets[row]), int(index_offsets[row + 1])
                handle.seek(start_byte)
                entry = json.loads(handle.read(end_byte - start_byte))
                start_atom, end_atom = int(structure_offsets[row]), int(structure_offsets[row + 1])
                result[row] = StructureRecord(
                    structure_id=entry["structure_id"],
                    sequence_id=entry["sequence_id"],
                    coordinates=tuple(tuple(float(value) for value in xyz) for xyz in coordinates[start_atom:end_atom]),
                    atom_names=tuple(entry["atom_names"]),
                    residue_names=tuple(entry["residue_names"]),
                    residue_indices=tuple(entry["residue_indices"]),
                    chain_ids=tuple(entry["chain_ids"]),
                    plddt=tuple(entry["plddt"]),
                    ptm=entry["ptm"],
                    metadata=entry["metadata"],
                )
        return result

    def _iter_index(self) -> Iterator[dict]:
        with self.index_path.open("rb") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ProcessingError("Zarr shard metadata index is corrupt") from exc

    def _scan_index(self, *, repair_trailing: bool) -> tuple[int, int, set[str], list[int]]:
        row_count = 0
        valid_end = 0
        ids: set[str] = set()
        valid_index_offsets = [0]
        with self.index_path.open("rb") as handle:
            while True:
                line_start = handle.tell()
                line = handle.readline()
                if not line:
                    break
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if repair_trailing and not handle.peek(1):
                        valid_end = line_start
                        break
                    raise ProcessingError("Zarr shard metadata index is corrupt") from exc
                structure_id = entry.get("structure_id")
                if not isinstance(structure_id, str) or structure_id in ids:
                    raise ProcessingError("Zarr shard index has a missing or duplicate structure ID")
                if int(entry.get("row", -1)) != row_count:
                    raise ProcessingError("Zarr shard index row numbers are not contiguous")
                ids.add(structure_id)
                row_count += 1
                valid_end = handle.tell()
                valid_index_offsets.append(valid_end)
        if not repair_trailing and valid_end != self.index_path.stat().st_size:
            raise ProcessingError("Zarr shard metadata index has an incomplete trailing row")
        return row_count, valid_end, ids, valid_index_offsets
