# Phase 2 — Package Foundation

## Goal

Create the package layout, shared errors, logging conventions, serialization boundaries, and documentation skeleton.

## Deliverables

- Importable `protein_scramble` package.
- Shared exception hierarchy.
- Logging utilities.
- Public package exports.
- Initial Sphinx site and main development-environment dependencies.
- Documentation build command.

## Pytest requirements

Create `tests/unit/test_package.py`, `tests/unit/test_errors.py`, and `tests/unit/test_serialization.py`.

Required tests:

- `test_public_package_imports_without_gpu_dependencies`
- `test_public_exports_are_stable`
- `test_validation_error_contains_field_context`
- `test_processing_error_contains_record_identifier`
- `test_logging_includes_stage_and_record_identifier`
- `test_sequence_serialization_round_trip`
- `test_structure_metadata_serialization_round_trip`

## Documentation requirements

- Sphinx builds locally.
- Documentation warnings fail the build.
- The home page links to architecture, getting started, workflows, and API reference.

## Acceptance criteria

- Package imports without CUDA, ESMFold, or model downloads.
- Focused pytest tests pass.
- A clean Sphinx HTML build completes.

## Documentation requirement

Every public package export and shared utility must have a useful docstring and
an inspectable Sphinx reference entry in the same change.

## Progress

- Added the `src/protein_scramble` package, public exports, domain errors, and
  contextual logging helpers.
- Added the Phase 2 unit tests; the full local pytest suite passes.
- Added the Sphinx source tree and navigation pages.
- Installed the documentation dependencies in the `protein_scramble`
  micromamba environment and verified a strict `sphinx-build -W` succeeds.
