# Phase 5 — Structure Storage, Analysis, and Export

## Goal

Store structures efficiently in lossless Zarr, retain metadata in Parquet, calculate structural metrics, and export selected structures for ChimeraX/VMD.

## Deliverables

- Zarr structure store.
- Variable-length offset/index support.
- Fixed-length dense backbone support.
- Optional full-atom coordinate dataset.
- Parquet metadata and manifest writer.
- PDB and optional mmCIF exporter.
- Multi-model/trajectory export.
- Pairwise distance calculation.
- Ensemble RMSD calculation.

## Pytest requirements

Create `tests/unit/test_zarr_store.py`, `tests/unit/test_structure_export.py`, `tests/unit/test_distances.py`, and `tests/unit/test_rmsd.py`.

Required tests:

- `test_zarr_store_round_trips_backbone_coordinates`
- `test_zarr_store_round_trips_variable_length_structure`
- `test_zarr_store_reads_only_requested_batch`
- `test_zarr_store_preserves_float32_coordinates`
- `test_structure_metadata_round_trips_in_parquet`
- `test_pdb_export_has_valid_atom_columns`
- `test_pdb_export_preserves_residue_and_chain_numbering`
- `test_pdb_export_writes_plddt_as_b_factor`
- `test_multimodel_export_preserves_frame_order`
- `test_distance_vector_has_expected_length`
- `test_rmsd_matrix_is_symmetric_with_zero_diagonal`

## Acceptance criteria

- Zarr is the only canonical coordinate store.
- PDB exports are generated only for selected records or trajectories.
- Exported fixtures load in a structural parser and are suitable for ChimeraX/VMD inspection.
- Storage tests do not require the large generated structures.

## Documentation requirement

The Zarr layout, Parquet boundary, selective-read behavior, metric definitions,
PDB formatting, and ChimeraX/VMD workflow must be documented alongside code.

## Progress

- Added a variable-length offset-based Zarr store and optional Parquet metadata
  writer.
- Added pairwise distance and RMSD metrics plus PDB and multi-model export.
- Added the storage/export guide and verified all Zarr and Parquet round-trip
  tests in the `protein_scramble` environment.
