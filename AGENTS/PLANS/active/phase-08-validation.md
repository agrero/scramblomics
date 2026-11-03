# Phase 8 — Validation

## Goal

Validate the rewritten pipeline against small fixtures and confirm exports can
be inspected by molecular viewers.

## Deliverables

- End-to-end fixture pipeline.
- Explicit list of intentional behavior changes.
- Small review batch exported for molecular inspection.

## Pytest requirements

Create and maintain `tests/integration/test_pipeline_fixture.py`.

Required tests:

- `test_fixture_pipeline_runs_from_sequence_to_annotation`
- `test_fixture_pipeline_is_restartable`
- `test_fixture_pipeline_preserves_identifiers`
- `test_fixture_pipeline_writes_expected_manifest`
- `test_fixture_export_can_be_reopened`
- `test_failed_fixture_record_does_not_hide_successful_records`

## Acceptance criteria

- The full fixture pipeline passes without the large dataset.
- Selected exports have been visually checked in ChimeraX or VMD.

## Documentation requirement

The fixture command, restart semantics, intentional behavior changes, and
viewer-inspection checklist must be documented.

## Progress

- Added a mock end-to-end fixture pipeline with prediction and annotation
  manifests and PDB export.
- Added the validation guide. Actual ChimeraX/VMD visual inspection remains a
  user/environment step and is not claimed here.
