"""Lossless Zarr coordinate storage with compact variable-length indexing."""

import json
from pathlib import Path
from typing import Iterable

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
