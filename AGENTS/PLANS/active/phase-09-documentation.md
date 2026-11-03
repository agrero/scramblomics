# Phase 9 — Sphinx Documentation and Review

## Goal

Produce in-depth, navigable documentation that makes the rewrite inspectable and maintainable.

## Deliverables

- Sphinx home page.
- Getting-started guide.
- Architecture and data-flow guide.
- ESMFold worker and batching guide.
- Zarr/Parquet storage guide.
- pydssp workflow guide.
- Molecular export guide for ChimeraX/VMD.
- API reference with autodoc and type hints.
- Troubleshooting and development guide.
- Runnable examples using small fixtures.

## Pytest and documentation checks

Create `tests/docs/test_documentation_examples.py` and `tests/docs/test_documentation_inventory.py`.

Required tests/checks:

- `test_documentation_examples_execute`
- `test_documentation_examples_use_small_fixtures`
- `test_public_modules_have_reference_pages`
- `test_public_symbols_have_docstrings`
- `test_documentation_build_has_no_warnings`
- `test_documentation_has_no_broken_internal_links`
- `test_architecture_page_mentions_zarr_esmfold_and_pydssp`
- `test_export_guide_mentions_chimerax_and_vmd`

The Sphinx build should also run with:

```bash
sphinx-build -W -b html docs docs/_build/html
```

## Acceptance criteria

- A reader can understand the architecture without reading implementation code first.
- Every completed public subsystem has a guide and API reference.
- Examples can be run without GPU hardware or the large dataset.
- Warnings and broken links fail validation.

## Documentation requirement

This phase is itself the documentation gate: every public subsystem must have
an API reference, a guide explaining its invariants and failure modes, and a
small runnable example or test.

## Progress

- Added guides for sequence operations, prediction, storage/export, pydssp,
  motifs, and validation.
- Added public-module inventory, docstring, architecture, export, and example
  checks.
- Added a CPU-only runnable example and verified the strict Sphinx build with
  warnings treated as errors.
