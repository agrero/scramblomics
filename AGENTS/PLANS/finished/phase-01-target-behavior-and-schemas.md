# Phase 1 — Target Behavior and Schemas

## Goal

Define the stable records and schemas that all later phases will use.

## Deliverables

- Sequence record.
- Structure record.
- Sequence trajectory record.
- Prediction manifest record.
- Secondary-structure annotation record.
- Motif result record.
- Schema documentation with examples.
- Tiny synthetic fixtures for sequences and structures.

## Pytest requirements

Create `tests/unit/test_models.py` and `tests/unit/test_schema_validation.py`.

Required tests:

- `test_sequence_record_requires_identifier_and_sequence`
- `test_sequence_record_rejects_invalid_residue_symbols`
- `test_structure_record_validates_coordinate_shape`
- `test_structure_record_rejects_mismatched_atom_metadata`
- `test_trajectory_record_preserves_ordered_path`
- `test_prediction_manifest_distinguishes_pending_success_and_failure`
- `test_secondary_structure_record_validates_residue_count`
- `test_motif_result_round_trips_through_serialized_form`

## Acceptance criteria

- Schemas are explicit and documented.
- Invalid boundary data fails with useful errors.
- All records round-trip without loss of identifiers or metadata.
- Tests use only in-memory fixtures.

## Documentation requirement

The record classes, validation invariants, serialization format, and examples
must be documented in the same change as their implementation.

## Completion evidence

- Implemented all six records in `src/protein_scramble/models.py`.
- Added JSON-compatible conversion helpers in `src/protein_scramble/serialization.py`.
- Added reusable tiny fixtures in `tests/fixtures/synthetic.py`.
- Added validation and round-trip coverage for every record family.
- Added schema examples in `docs/reference/schemas.rst`.
- Targeted Phase 1 tests pass: 15 passed.
- Strict Sphinx documentation build passes with `-W`.
