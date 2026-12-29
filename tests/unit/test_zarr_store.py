import pytest

from protein_scramble import StructureRecord
from protein_scramble.storage import ZarrStructureShard, ZarrStructureStore


def _record(identifier, length):
    return StructureRecord(identifier, identifier, tuple((i, 0, 0) for i in range(length)), ("CA",) * length, ("ALA",) * length, tuple(range(1, length + 1)), ("A",) * length)


def test_zarr_store_round_trips_backbone_coordinates(tmp_path):
    pytest.importorskip("zarr", reason="install zarr for canonical coordinate-store tests")
    store = ZarrStructureStore(tmp_path / "structures.zarr")
    store.write((_record("one", 2),))
    assert store.read_batch(("one",))["one"] == ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))


def test_zarr_store_round_trips_variable_length_structure(tmp_path):
    pytest.importorskip("zarr", reason="install zarr for canonical coordinate-store tests")
    store = ZarrStructureStore(tmp_path / "structures.zarr")
    store.write((_record("one", 2), _record("two", 4)))
    assert len(store.read_batch(("two",))["two"]) == 4


def test_zarr_store_reads_only_requested_batch(tmp_path):
    pytest.importorskip("zarr", reason="install zarr for canonical coordinate-store tests")
    store = ZarrStructureStore(tmp_path / "structures.zarr")
    store.write((_record("one", 2), _record("two", 4)))
    assert tuple(store.read_batch(("two",))) == ("two",)


def test_zarr_store_preserves_float32_coordinates(tmp_path):
    pytest.importorskip("zarr", reason="install zarr for canonical coordinate-store tests")
    store = ZarrStructureStore(tmp_path / "structures.zarr")
    store.write((_record("one", 2),))
    import zarr
    assert zarr.open_group(str(tmp_path / "structures.zarr"), mode="r")["coordinates"].dtype.name == "float32"


def test_structure_metadata_round_trips_in_parquet(tmp_path):
    pytest.importorskip("pyarrow", reason="install pyarrow for Parquet tests")
    from protein_scramble.structure_export import write_metadata_parquet
    import pandas as pd
    path = tmp_path / "metadata.parquet"
    write_metadata_parquet((_record("one", 2),), path)
    assert pd.read_parquet(path).iloc[0]["structure_id"] == "one"


def test_zarr_shard_appends_and_round_trips_full_atom_records(tmp_path):
    shard = ZarrStructureShard(tmp_path / "job-1.zarr", coordinate_chunk_atoms=4)
    first = StructureRecord(
        "one", "seq-one", ((1, 2, 3), (4, 5, 6)),
        ("N", "CA"), ("ALA", "ALA"), (1, 1), ("A", "A"), (82.0,), 0.7,
        {"backend": "esmfold", "revision": "abc"},
    )
    second = StructureRecord(
        "two", "seq-two", ((7, 8, 9),), ("CA",), ("GLY",), (1,), ("A",), (91.0,), 0.8,
    )

    assert shard.append(first) == 0
    assert shard.append(second) == 1
    restored = shard.read_batch(("two", "one"))
    assert restored == {"one": first, "two": second}
    assert shard.ids() == ("one", "two")
    assert shard.read_rows((1,)) == {1: second}
    assert shard.group["coordinates"].dtype.name == "float32"


def test_zarr_shard_recovery_discards_uncommitted_tail(tmp_path):
    path = tmp_path / "job-1.zarr"
    writer = ZarrStructureShard(path)
    writer.append(_record("committed", 2))
    writer.group["coordinates"].resize((4, 3))
    writer.group["offsets"].resize((3,))
    writer.index_path.write_bytes(writer.index_path.read_bytes() + b'{"partial":')

    recovered = ZarrStructureShard(path)
    assert recovered.ids() == ("committed",)
    assert recovered.group["coordinates"].shape == (2, 3)
    assert recovered.group["offsets"].shape == (2,)
    assert recovered.index_path.read_bytes().endswith(b"\n")


def test_zarr_shard_batch_append_recovers_only_complete_index_rows(tmp_path):
    path = tmp_path / "batch.zarr"
    shard = ZarrStructureShard(path)
    assert shard.append_many((_record("first", 2), _record("second", 3))) == (0, 1)
    first_line = shard.index_path.read_bytes().splitlines(keepends=True)[0]
    shard.index_path.write_bytes(first_line + b'{"partial":')

    recovered = ZarrStructureShard(path)
    assert recovered.ids() == ("first",)
    assert recovered.group["coordinates"].shape == (2, 3)
    assert recovered.read_rows((0,))[0].sequence_id == "first"
