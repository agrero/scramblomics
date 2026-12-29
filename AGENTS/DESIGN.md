# Rewrite Design Philosophy

## North star

The project should make it easy to answer this question reliably:

> Given a sequence or a sequence space, can we generate, store, inspect, and analyze predicted structures reproducibly at the largest throughput our available GPUs can sustain?

## Architectural shape

```text
Sequence records
      ↓
Sequence operations
      ↓
ESMFold worker pool
      ↓
Zarr coordinates + Parquet manifest
      ↓
pydssp / structural analysis / motif analysis
      ↓
Selected PDB or mmCIF exports for inspection
```

## Separation of concerns

### Domain layer

Contains sequence records, structure records, trajectories, annotations, and algorithms. It should not know whether data came from PDB, Zarr, Parquet, or a particular scheduler.

### Storage layer

Handles Zarr coordinate arrays, Parquet metadata, manifests, and serialization. Storage code should expose domain objects or typed arrays rather than leaking storage-specific details into algorithms.

### Prediction layer

Owns ESMFold loading, token-aware batching, GPU worker lifecycle, retry behavior, confidence extraction, and prediction manifests.

### Analysis layer

Consumes coordinate arrays directly. pydssp should receive backbone coordinates without an unnecessary PDB round trip.

### Export layer

Converts selected stored structures into PDB/mmCIF for ChimeraX, VMD, and human inspection. Export is on demand and never the canonical storage path.

## Data contracts

Every persisted result needs:

- A stable identifier.
- A documented schema.
- A producer/model version.
- Processing metadata.
- A success or failure status.

## Storage philosophy

Use lossless `float32` full-atom coordinates as canonical prediction data. Store atom names and residue identities alongside coordinates; consume ESMFold padding masks while packing valid atoms rather than persisting padding as fake atoms. Derive CA and backbone views for analyses. Use Zarr for array data and Parquet for metadata, manifests, confidence scores, and derived annotations.

Use chunking based on the actual access pattern:

- Prediction writes should align with worker batches.
- pydssp reads should align with structure batches.
- Single-structure inspection should avoid reading unrelated structures.

## Prediction philosophy

Structure prediction is the rate-limiting step. Optimize it through orchestration before attempting invasive model changes:

- Persistent workers.
- One model replica per GPU.
- Length-aware token budgets.
- Sequence-length buckets.
- Model caching.
- Asynchronous result writing.
- Resumable manifests.

## Reproducibility philosophy

Record every setting that can change an output, including:

- Input sequence and identifier.
- ESMFold model revision.
- Device and precision.
- Number of recycles.
- Chunk size.
- Random seed where relevant.
- Software version.

## Testing philosophy

Use a pyramid:

1. Pure unit tests for algorithms and serializers.
2. Property tests for invariants and round trips.
3. Integration tests using tiny synthetic structures.
4. Optional hardware/model tests for ESMFold and pydssp.

No core test should require the 90 GB generated data directory, a production GPU, or internet access.

## Deferred features

UMAP, clustering, sampling, Plotly dashboards, notebooks, configuration frameworks, and CLIs should not influence the core APIs until the core pipeline is stable.
