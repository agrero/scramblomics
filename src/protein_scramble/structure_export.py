"""On-demand PDB export for ChimeraX, VMD, and other molecular viewers."""

from pathlib import Path
from typing import Iterable

from .models import StructureRecord


def structure_to_pdb(record: StructureRecord) -> str:
    """Render one structure as a PDB string with pLDDT in the B-factor column."""

    plddt_by_residue = dict(zip(record.residue_keys, record.plddt)) if record.plddt else {}
    lines = []
    for atom_number, (coordinate, atom, residue, residue_index, chain) in enumerate(
        zip(record.coordinates, record.atom_names, record.residue_names, record.residue_indices, record.chain_ids), 1
    ):
        b_factor = plddt_by_residue.get((chain, residue_index), 0.0)
        x, y, z = coordinate
        lines.append(
            f"ATOM  {atom_number:5d} {atom:>4s} {residue:>3s} {chain:1s}{residue_index:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{b_factor:6.2f}          {atom[:1]:>2s}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def write_pdb(record: StructureRecord, path: str | Path) -> None:
    """Write one selected structure as a PDB file."""

    Path(path).write_text(structure_to_pdb(record), encoding="utf-8")


def write_multimodel_pdb(records: Iterable[StructureRecord], path: str | Path) -> None:
    """Write an ordered iterable of structures as PDB MODEL frames."""

    lines = []
    for model_number, record in enumerate(records, 1):
        lines.append(f"MODEL     {model_number:4d}")
        lines.extend(structure_to_pdb(record).rstrip().splitlines()[:-1])
        lines.append("ENDMDL")
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metadata_parquet(records: Iterable[StructureRecord], path: str | Path) -> None:
    """Write structure metadata to Parquet using an installed pandas engine."""

    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Parquet output requires pandas and a parquet engine") from exc
    frame = pd.DataFrame(
        [{"structure_id": record.structure_id, "sequence_id": record.sequence_id, "ptm": record.ptm} for record in records]
    )
    try:
        frame.to_parquet(path, index=False)
    except ImportError as exc:
        raise RuntimeError("Parquet output requires an engine such as pyarrow") from exc
