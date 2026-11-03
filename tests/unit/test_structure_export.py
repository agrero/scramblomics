from protein_scramble import StructureRecord
from protein_scramble.structure_export import structure_to_pdb, write_multimodel_pdb


def _record(identifier, offset=0):
    return StructureRecord(identifier, identifier, ((offset, 0, 0), (offset + 1, 0, 0)), ("CA", "CA"), ("ALA", "GLY"), (1, 2), ("A", "A"), (91.0, 82.0))


def test_pdb_export_has_valid_atom_columns():
    line = structure_to_pdb(_record("one")).splitlines()[0]
    assert line.startswith("ATOM  ")
    assert float(line[30:38]) == 0.0


def test_pdb_export_preserves_residue_and_chain_numbering():
    lines = structure_to_pdb(_record("one")).splitlines()
    assert lines[0][21] == "A" and int(lines[0][22:26]) == 1
    assert int(lines[1][22:26]) == 2


def test_pdb_export_writes_plddt_as_b_factor():
    lines = structure_to_pdb(_record("one")).splitlines()
    assert float(lines[0][60:66]) == 91.0
    assert float(lines[1][60:66]) == 82.0


def test_multimodel_export_preserves_frame_order(tmp_path):
    path = tmp_path / "trajectory.pdb"
    write_multimodel_pdb((_record("first", 0), _record("second", 10)), path)
    text = path.read_text(encoding="utf-8")
    assert text.index("MODEL        1") < text.index("MODEL        2")
    assert text.count("ENDMDL") == 2
