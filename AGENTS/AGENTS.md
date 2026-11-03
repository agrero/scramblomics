# Rewrite Agent Rules

## Purpose

These rules govern the ground-up rewrite described in `REWRITE_PLAN.md`. The rewrite is a focused Python library for sequence manipulation, high-throughput ESMFold prediction, compact structure storage, pydssp annotation, motif analysis, and molecular-structure export.

## Scope

The initial rewrite includes:

- Sequence input/output, scrambling, and sequence-space trajectories.
- ESMFold as the only structure-prediction backend.
- One persistent ESMFold worker per GPU.
- Length-aware token batching and resumable prediction manifests.
- Lossless Zarr coordinate storage.
- Parquet metadata and analysis results.
- Direct pydssp secondary-structure annotation.
- Motif detection and secondary-structure statistics.
- On-demand PDB/mmCIF exports for ChimeraX and VMD.
- In-depth Sphinx documentation in the main development environment.

The initial rewrite does not include UMAP, clustering, sampling, Plotly dashboards, notebooks, a project-wide configuration framework, or a CLI.

## Required workflow

1. Read `DESIGN.md` and the relevant phase plan before changing code.
2. Implement the smallest coherent unit of behavior.
3. Add or update pytest tests in the same change.
4. Run focused tests first, then the full available test suite.
5. Document the completed code in the same change: public docstrings, a Sphinx
   reference or guide page, and a runnable small example when the behavior is
   user-facing.
6. Record assumptions, compatibility decisions, and unresolved issues.

## Test-first requirements

- Every phase plan must name concrete pytest files and test names.
- A feature is not complete until its specified tests pass.
- Tests must use small synthetic fixtures and must not require the existing large dataset.
- GPU, model-download, and external-tool tests must have mocked or marked integration variants.
- Tests must not silently skip required behavior; optional dependency skips must explain why.
- Randomized behavior must use an explicit seed in tests.

## Data and storage rules

- Zarr is the canonical lossless coordinate store.
- Parquet is the canonical metadata, manifest, and tabular-result format.
- PDB/mmCIF are export/interchange formats, not canonical storage.
- Do not inspect, rewrite, or migrate the large generated structure directories during the initial implementation.
- Preserve sequence and structure identifiers across every pipeline stage.
- Never silently overwrite a completed prediction.
- Failed records must be represented in an error manifest.

## ESMFold rules

- Load the model once per worker process, not once per sequence.
- Use one independent worker/model replica per GPU.
- Batch by token budget and sequence length, not only by item count.
- Record model version, precision, device, recycle count, chunk size, and runtime.
- Handle out-of-memory failures by retrying with a smaller batch or safer memory settings.
- Keep credentials and access tokens out of source code.

## Code quality rules

- Prefer small modules with one clear responsibility.
- Keep scientific algorithms independent from file formats and orchestration.
- Use typed public interfaces and validate boundary inputs.
- Avoid hidden global state and import-time work.
- Do not catch broad exceptions without recording the failed input and reason.
- Make serialization round trips explicit and tested.

## Documentation rules

- Public classes and functions need useful docstrings.
- No code unit is finished until its behavior is documented in the same change.
- Documentation must be updated alongside tests, not deferred to a later phase.
- Guides should explain purpose, inputs, outputs, invariants, failure modes, and examples.
- Sphinx warnings and broken links are failures.
- Documentation examples must be runnable with small fixtures.
- Review generated HTML after each major phase.

## Completion rule

A phase can move from `PLANS/active/` to `PLANS/finished/` only when its implementation, specified pytest tests, documentation, and acceptance criteria are complete.
