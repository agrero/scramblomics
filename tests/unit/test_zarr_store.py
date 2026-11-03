import pytest

from protein_scramble import StructureRecord
from protein_scramble.storage import ZarrStructureStore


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
