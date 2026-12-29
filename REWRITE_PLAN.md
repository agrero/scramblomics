# Protein Scramble Rewrite Plan

## Revised scope

Rebuild the project around a small, testable pipeline for protein sequence manipulation, high-throughput ESMFold structure prediction, structural analysis, secondary-structure annotation, and motif analysis.

The following areas are explicitly deferred:

- UMAP and other dimensionality-reduction workflows
- Clustering and representative sampling
- Visualization and Plotly output
- Configuration framework and command-line interface

The existing generated structures and large Parquet datasets will remain untouched and will be treated as external inputs during the initial rewrite.

Documentation is part of the implementation, not a final cleanup task. Every completed subsystem should have both tests and reviewable Sphinx documentation.

## Current cleanup

Removed:

- Python bytecode and `__pycache__` files
- The Vim swap file
- Both notebooks

The existing Python modules, environment specification, installer, and generated data remain available as reference material until replacement behavior is validated.

## Design principles

1. Keep sequence, structure, and analysis logic independent from external model/tool APIs.
2. Use explicit, documented data models instead of loosely defined DataFrame mutations.
3. Make each processing stage independently testable and resumable.
4. Use stable identifiers and documented schemas for every persisted result.
5. Avoid silently dropping failed records; record failures with enough context to retry them.
6. Keep credentials out of source code.
7. Use deterministic seeds wherever randomness is part of an algorithm.
8. Start with small fixtures and synthetic examples before using the large generated dataset.

## Reduced architecture

```text
src/protein_scramble/
  models.py                  Shared records and schema definitions
  sequences/
    reader.py                Sequence readers and writers
    scramble.py              Constrained sequence permutation
    evolve.py                Sequence-space search and trajectories
  structures/
    esmfold.py               ESMFold loading, batching, and inference
    store.py                 Compact binary structure storage
    pdb.py                   PDB parsing and writing
    export.py                On-demand ChimeraX/VMD-compatible structure export
    distances.py             Coordinate and pairwise-distance calculations
    ensembles.py             Ensemble statistics such as RMSD
  annotations/
    secondary_structure.py  pydssp annotation from backbone coordinates
    motifs.py                Motif detection and secondary-structure statistics
  visualization/
    molecular_exports.py     Viewer-oriented PDB/mmCIF and trajectory exports

tests/
  unit/
  integration/

docs/
  conf.py
  index.rst
  getting_started.rst
  architecture.rst
  workflows/
  reference/
  development.rst

  Makefile

data/                        External or locally configured data root
```

The first implementation should remain usable as a Python library. A configuration system and CLI can be added later once the core APIs are stable.

## Documentation environment

Sphinx will run in the project’s main development micromamba environment. Documentation dependencies should be added to that environment alongside the rewrite’s normal development and test dependencies.

The documentation environment should contain only the tools needed to build and inspect the docs, including:

- Python
- Sphinx
- A readable Sphinx theme such as `furo`
- `sphinx-autodoc-typehints`
- `myst-parser` for Markdown support where useful
- `sphinx-copybutton`
- The rewrite package installed in editable mode without requiring GPU-only dependencies

The documentation build should not require GPU hardware or the large scientific datasets. GPU-only dependencies should remain optional or be mocked during a documentation-only build.

## Sphinx documentation structure

The site should be organized for both learning and review:

```text
Documentation home
├── Project overview
├── Getting started
│   ├── Installation
│   ├── First sequence workflow
│   └── First ESMFold prediction
├── Architecture
│   ├── Data flow
│   ├── Package boundaries
│   ├── ESMFold worker model
│   └── Persisted schemas
├── Workflows
│   ├── Read and validate sequences
│   ├── Scramble sequences safely
│   ├── Evolve through sequence space
│   ├── Predict structures across GPUs
│   ├── Analyze distances and RMSD
│   ├── Annotate secondary structure
│   └── Discover and analyze motifs
├── Reference
│   ├── Sequence API
│   ├── ESMFold API
│   ├── Structure API
│   ├── Annotation API
│   └── Data models
├── Operations and troubleshooting
└── Development guide
```

Each documented component should explain:

- What problem it solves
- Its inputs and outputs
- Its invariants and failure modes
- A minimal working example
- Performance and memory considerations
- How it interacts with neighboring components
- How it is tested

The ESMFold documentation should additionally explain token-budget batching, GPU worker lifecycle, checkpoint caching, retry behavior, out-of-memory handling, output manifests, and how to benchmark throughput.

## Documentation review requirements

The documentation should be easy to inspect locally:

- Build HTML with a single documented command from the main development environment.
- Fail the build on broken references and missing API targets.
- Include source links and line-level examples where useful.
- Include diagrams or clear text flow diagrams for the pipeline and worker system.
- Keep examples small enough to run without the large generated dataset.
- Add a development checklist showing which modules, tests, and docs are complete.
- Treat documentation warnings as build failures.

## Core contracts

### Sequence records

Define one canonical sequence record containing:

- Stable sequence identifier
- Sequence string
- Optional source metadata
- Optional parent/reference identifier

Existing indexed text files and Parquet files should be converted into this representation at the input boundary.

### Sequence trajectories

A trajectory should contain:

- Starting sequence identifier
- Target sequence identifier
- Ordered sequence identifiers visited
- Distance-to-target values
- Search settings and random seed
- Completion status

Trajectory generation should have explicit stopping and exhaustion behavior.

### ESMFold prediction

ESMFold is the sole structure-prediction backend for the initial rewrite. The design should support a clean predictor interface equivalent to:

```python
predict(sequence) -> Structure
predict_batch(sequences) -> list[Structure]
```

The implementation should use the official ESMFold model and preserve a provider boundary so alternative models can be added later without shaping the initial design.

The rate-limiting prediction service should support:

- One persistent ESMFold model replica per GPU.
- Length-aware batching based on a maximum token budget.
- Sequence-length buckets to reduce padding waste.
- Mixed precision where validated on the available GPUs.
- Chunked attention as a memory fallback for long sequences.
- Automatic batch splitting after out-of-memory failures.
- Atomic outputs and a resumable prediction manifest.
- Model-weight caching so workers do not repeatedly download checkpoints.
- Per-sequence confidence metrics and runtime measurements.

### Structure records

The internal structure representation should include:

- Sequence identifier
- Coordinates
- Atom and residue identifiers
- Confidence values when available
- Model/provider metadata

PDB should be treated as an interchange format rather than the primary internal model.

### Secondary structure

pydssp will be the only secondary-structure implementation because it can operate directly on backbone coordinate arrays without materializing temporary PDB files.

The canonical annotation schema should include:

- Sequence identifier
- Residue position
- Secondary-structure label
- Per-structure counts of helix, sheet, turn, and disordered/coil residues
- Provider and processing metadata

The primary path should be:

```text
Compact backbone coordinates → pydssp → canonical labels and counts
```

## Structure storage

Predicted structures should not be stored permanently as individual PDB text files. Zarr will be the canonical structure store, with compressed chunked arrays and separate Parquet metadata tables.

The first store should support:

- Structure and sequence identifiers
- Variable-length structures through offsets and counts
- All valid full-atom coordinates with atom and residue identities
- Derived backbone coordinates for `N`, `CA`, `C`, and `O`
- Atom and residue metadata
- ESMFold atom existence masks applied during conversion so padded slots are
  not stored as atoms; retained atom names provide the packed-coordinate map
- pLDDT, pTM, model version, and prediction metadata
- Chunked reads and batch iteration
- Lossless coordinate storage; lossy protein-specific compression is deferred

For fixed-length sequence variants, a dense Zarr backbone layout such as `[structures, residues, 4, 3]` should be supported. The store must expose on-demand PDB and, where useful, mmCIF conversion for molecular viewers, but neither text format should be the permanent storage format.

## Molecular visualization and export

Viewer interoperability is part of the core workflow. Users must be able to inspect Zarr-backed structures with tools such as ChimeraX and VMD without manually reconstructing files.

The export layer should support:

- Single-structure PDB export
- Optional mmCIF export for larger or metadata-rich structures
- Multi-model PDB or trajectory export for sequence/structure paths
- Stable chain and residue numbering
- pLDDT values written as B-factors when available
- Export manifests mapping structure IDs to generated files
- Explicit temporary-output and persistent-export modes

The canonical direction is:

```text
Zarr coordinates + metadata → viewer-compatible export → ChimeraX/VMD
```

Visualization should not require permanent PDB copies for every structure. Exports should be generated for selected structures, trajectories, or review batches.

### Motifs

Motif analysis should define:

- Token alphabet
- Motif length
- Sliding-window behavior
- Sequence-boundary behavior
- Matching-row identifiers
- Mapping from motif positions to secondary-structure annotations

## Rewrite phases

### Phase 1: Define the reduced target behavior

- Identify the sequence, structure, annotation, and motif behaviors worth keeping.
- Define the schemas above.
- Decide which current bugs or ambiguous behaviors should be intentionally changed.
- Create tiny sequence, PDB, and secondary-structure fixtures.
- Create the Sphinx site skeleton and documentation environment.
- Document the target architecture before implementing it.

### Phase 2: Build the foundation

- Create the package layout.
- Implement shared models and schema validation.
- Add logging and structured error reporting.
- Implement sequence and PDB serialization.
- Add unit tests for all parsers and round trips.

### Phase 3: Rebuild sequence operations

- Implement safe, bounded sequence scrambling.
- Prevent accidental factorial-scale permutation jobs.
- Implement optimized Hamming-distance calculations.
- Rebuild trajectory search as a pure component.
- Add deterministic random seeds and explicit termination conditions.

### Phase 4: Rebuild ESMFold prediction

- Implement the ESMFold predictor and model-loading lifecycle.
- Implement one persistent worker process per GPU.
- Implement length-aware token batching.
- Benchmark batch budgets, precision, chunk size, and recycle count.
- Move authentication to environment-based credentials.
- Support batching, device selection, retries, and resumable outputs.
- Add a mock predictor for tests so tests do not require model downloads or GPUs.

### Phase 5: Rebuild structural analysis, storage, and export

- Implement the Zarr structure store.
- Implement backbone and optional full-atom coordinate access.
- Implement on-demand PDB/mmCIF rendering for molecular viewers.
- Implement selected-structure and trajectory export manifests.
- Implement robust PDB coordinate extraction.
- Implement pairwise structural-distance calculations.
- Implement ensemble RMSD and summary statistics.
- Define behavior for malformed, incomplete, or incompatible structures.
- Add batch processing without loading the entire dataset into memory.

### Phase 6: Rebuild secondary-structure annotation

- Add the pydssp direct-coordinate implementation.
- Normalize pydssp output to the canonical schema.
- Make processing resumable and write an error manifest.

### Phase 7: Rebuild motif analysis and molecular exports

- Implement bounded motif matching against the canonical sequence records.
- Calculate motif-position secondary-structure statistics.
- Validate motif results against hand-built fixtures.
- Produce persisted tabular results for later visualization.
- Validate exported structures in ChimeraX or VMD using small review fixtures.

### Phase 8: Validate and retire old code

- Run the new implementation on small fixtures.
- Compare selected outputs with the existing modules.
- Run against a small subset of existing generated data without rewriting the data directories.
- Document intentional compatibility differences.
- Remove obsolete modules only after replacement coverage is confirmed.

### Phase 9: Documentation and review

- Keep API reference pages synchronized with public code.
- Add conceptual guides for every completed pipeline stage.
- Add runnable examples using small fixtures.
- Build the documentation in the project’s main development micromamba environment.
- Review the generated HTML after each major phase.
- Publish or archive the built HTML when a milestone is complete.

## Deferred work

The following are not part of the first rewrite:

- GPU UMAP and dimensionality reduction
- K-means or other clustering
- Balanced or representative sampling
- Plotly dashboards and animated analytical visualizations
- A project-wide configuration framework
- A command-line interface
- Notebook-based workflows

Their future interfaces should not constrain the first implementation. Molecular structure export is not deferred because it is required for inspecting and validating predictions. The core pipeline should expose clean Python APIs that can support richer visualization later.

## Testing strategy

- Unit tests for sequence parsing, chunking, scrambling, Hamming distance, trajectory search, PDB parsing, motif matching, and secondary-structure aggregation.
- Property tests for sequence round trips and distance invariants.
- Integration tests using tiny synthetic sequence and structure fixtures.
- Mocked structure-prediction tests that do not require model downloads, credentials, or GPUs.
- Optional integration tests for ESMFold and pydssp when their external dependencies are available.
- No test should require the existing large dataset.
- Documentation builds should run without requiring the large dataset or a GPU.
- Documentation warnings and broken links should fail validation.

## Operational requirements

- Long-running stages should accept input and output paths, batch size, worker count, device, and seed through Python APIs initially.
- Outputs should be written atomically where possible.
- Failed records should be reported rather than silently skipped.
- External executables should be checked before processing begins.
- Generated datasets should eventually live outside the source tree under a documented data root.
- Documentation should be built in the main development micromamba environment and checked in CI or as a required local validation step.

## Decisions to make before implementation

1. Whether Pandas remains the primary table library.
2. Whether Parquet remains the canonical persisted format.
3. Whether sequence identifiers are numeric or opaque strings.
4. Which old outputs, if any, need compatibility.

## Immediate next step

Create the reduced package skeleton, shared schema definitions, and Sphinx documentation environment. Document the intended architecture first, then implement and test sequence I/O, bounded scrambling, and trajectory handling before implementing the ESMFold worker, batching, and resumable-output system.
