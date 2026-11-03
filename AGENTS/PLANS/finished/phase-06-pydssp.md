# Phase 6 — pydssp Secondary Structure

## Goal

Calculate secondary-structure labels and content directly from backbone coordinate arrays.

## Deliverables

- pydssp adapter accepting backbone batches.
- Canonical residue-level labels.
- Per-structure helix, sheet, turn, and coil/disorder counts.
- Batch processing and resumable annotation manifest.
- Validation for missing atoms, malformed lengths, and failed records.

## Pytest requirements

Create `tests/unit/test_secondary_structure.py` and `tests/integration/test_pydssp_optional.py`.

Required tests:

- `test_backbone_batch_is_converted_to_pydssp_shape`
- `test_secondary_structure_labels_preserve_structure_ids`
- `test_secondary_structure_counts_sum_to_residue_count`
- `test_missing_backbone_atoms_are_reported`
- `test_malformed_structure_does_not_abort_batch`
- `test_annotation_manifest_is_resumable`
- `test_annotation_results_round_trip_through_parquet`

Optional integration tests:

- `test_pydssp_assigns_known_alpha_helix_fixture`
- `test_pydssp_assigns_known_beta_sheet_fixture`

## Acceptance criteria

- The primary path never renders PDB to run pydssp.
- Labels and counts use one documented schema.
- Failed records are retained in an error manifest.

## Documentation requirement

The direct array shape, pydssp label alphabet, count definitions, failure
handling, and resumable annotation workflow must be documented with examples.

## Completion evidence

- Added direct backbone-array normalization, pydssp adapter, canonical counts,
  and a resumable annotation manifest.
- Added validation for malformed coordinate shapes, non-finite values, label
  lengths, and batch identifier alignment.
- Added Parquet round-trip coverage.
- Added frozen idealized alpha-helix and beta-sheet fixtures with real pydssp
  integration tests.
- Phase 6 focused tests pass: 9 passed.
- Strict Sphinx documentation build passes with `-W`.
