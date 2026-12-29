#!/usr/bin/env python3
"""Exercise append, reopen, and selective reads for an Expanse Zarr shard."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from protein_scramble.models import StructureRecord
from protein_scramble.storage import ZarrStructureShard


def _record(index: int, residues: int) -> StructureRecord:
    sequence_id = f"zarr-probe-{index:08d}"
    residue_atoms = ("N", "CA", "C", "O", "CB")
    atom_names = residue_atoms * residues
    residue_names = ("ALA",) * (residues * len(residue_atoms))
    residue_indices = tuple(
        residue for residue in range(1, residues + 1) for _ in residue_atoms
    )
    coordinates = tuple(
        (float(index), float(residue), float(atom))
        for residue in range(residues)
        for atom in range(len(residue_atoms))
    )
    return StructureRecord(
        structure_id=sequence_id,
        sequence_id=sequence_id,
        coordinates=coordinates,
        atom_names=atom_names,
        residue_names=residue_names,
        residue_indices=residue_indices,
        chain_ids=("A",) * (residues * len(residue_atoms)),
        plddt=(90.0,) * residues,
        ptm=0.5,
        metadata={"probe": "zarr-storage", "index": index},
    )


def _file_totals(root: Path) -> tuple[int, int]:
    files = total_bytes = 0
    for directory, _, names in os.walk(root):
        for name in names:
            files += 1
            try:
                total_bytes += (Path(directory) / name).stat().st_size
            except OSError:
                pass
    return files, total_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("write", "read"), required=True)
    parser.add_argument("--shard", required=True, help="shared path to one test Zarr shard")
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--residues", type=int, default=200)
    args = parser.parse_args()
    if args.records < 1 or args.batch_size < 1 or args.residues < 1:
        parser.error("--records, --batch-size, and --residues must be positive")
    shard_path = Path(args.shard)
    started = time.time()

    if args.mode == "write":
        if shard_path.exists() and any(shard_path.iterdir()):
            parser.error("write mode requires a new or empty shard directory")
        with ZarrStructureShard(shard_path, mode="a") as shard:
            for start in range(0, args.records, args.batch_size):
                stop = min(args.records, start + args.batch_size)
                shard.append_many(
                    _record(index, args.residues) for index in range(start, stop)
                )
        result = {"mode": "write", "records": args.records, "shard": str(shard_path)}
    else:
        with ZarrStructureShard(shard_path, mode="r") as shard:
            if len(shard.ids()) != args.records:
                raise SystemExit(f"expected {args.records} rows, found {len(shard.ids())}")
            probe_rows = tuple(dict.fromkeys((0, args.records // 2, args.records - 1)))
            restored = shard.read_rows(probe_rows)
            for row in probe_rows:
                expected = _record(row, args.residues)
                if restored[row] != expected:
                    raise SystemExit(f"round-trip mismatch in shard row {row}")
            coordinate_dtype = shard.group["coordinates"].dtype.name
            if coordinate_dtype != "float32":
                raise SystemExit(f"expected float32 coordinates, found {coordinate_dtype}")
        result = {
            "mode": "read",
            "records": args.records,
            "residues_per_structure": args.residues,
            "selective_rows_checked": list(probe_rows),
            "coordinate_dtype": coordinate_dtype,
            "shard": str(shard_path),
        }

    files, total_bytes = _file_totals(shard_path)
    result["residues_per_structure"] = args.residues
    result["file_count"] = files
    result["total_bytes"] = total_bytes
    result["elapsed_seconds"] = time.time() - started
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
