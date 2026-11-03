# Phase 8 — Validation and Retirement

## Goal

Validate the new pipeline against small fixtures and selected legacy behavior, then retire obsolete modules safely.

## Deliverables

- End-to-end fixture pipeline.
- Compatibility comparison report.
- Explicit list of intentional behavior changes.
- Legacy-module retirement checklist.
- Small review batch exported for molecular inspection.

## Pytest requirements

Create `tests/integration/test_pipeline_fixture.py` and `tests/integration/test_legacy_comparison.py`.

Required tests:

- `test_fixture_pipeline_runs_from_sequence_to_annotation`
- `test_fixture_pipeline_is_restartable`
- `test_fixture_pipeline_preserves_identifiers`
- `test_fixture_pipeline_writes_expected_manifest`
- `test_fixture_export_can_be_reopened`
- `test_legacy_comparison_reports_expected_difference_categories`
- `test_failed_fixture_record_does_not_hide_successful_records`

## Acceptance criteria

- The full fixture pipeline passes without the large dataset.
- Every retired module has a replacement or an explicit deprecation note.
- Selected exports have been visually checked in ChimeraX or VMD.
- Legacy code is not deleted until comparison evidence is recorded.

## Documentation requirement

The fixture command, restart semantics, comparison categories, intentional
behavior changes, and viewer-inspection checklist must be documented before
legacy retirement.

## Progress

- Added a mock end-to-end fixture pipeline with prediction and annotation
  manifests and PDB export.
- Added explicit legacy comparison categories and integration tests.
- Added the validation guide. Actual ChimeraX/VMD visual inspection remains a
  user/environment step and is not claimed here.
