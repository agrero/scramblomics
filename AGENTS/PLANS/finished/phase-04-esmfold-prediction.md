# Phase 4 — ESMFold Prediction

## Goal

Build the rate-limiting prediction service with persistent one-worker-per-GPU execution.

## Deliverables

- ESMFold model loader.
- Predictor interface.
- Length-aware token batcher.
- Sequence-length bucketing.
- Persistent GPU worker process.
- Retry and out-of-memory batch splitting.
- Model-cache handling.
- Prediction manifest and confidence metrics.
- Mock predictor for tests.

## Pytest requirements

Create `tests/unit/test_batching.py`, `tests/unit/test_prediction_manifest.py`, `tests/unit/test_worker.py`, and `tests/integration/test_esmfold_optional.py`.

Required tests:

- `test_batcher_respects_maximum_token_budget`
- `test_batcher_groups_similar_lengths`
- `test_batcher_preserves_input_order_in_results`
- `test_batcher_handles_single_sequence_longer_than_budget`
- `test_worker_loads_model_once`
- `test_worker_routes_batch_to_requested_device`
- `test_worker_retries_oom_with_smaller_batch`
- `test_worker_records_per_sequence_failure`
- `test_successful_prediction_is_not_overwritten`
- `test_manifest_resume_skips_completed_records`
- `test_manifest_records_model_and_runtime_settings`
- `test_mock_predictor_matches_predictor_interface`

Optional integration tests:

- `test_real_esmfold_predicts_tiny_sequence`
- `test_real_esmfold_batch_matches_single_prediction_within_tolerance`

## Acceptance criteria

- The mock test suite passes without a GPU or model download.
- A worker loads ESMFold once and processes multiple batches.
- OOM recovery is tested with a simulated failure.
- A benchmark records sequences/hour, GPU utilization, peak VRAM, and failure rate.

## Documentation requirement

Batching, worker lifecycle, device routing, retry behavior, manifest semantics,
and the model-loader boundary must be documented with a CPU-runnable mock
example before this phase is complete.

## Completion evidence

- Added `ESMFoldSettings` and a lazy Hugging Face
  `EsmForProteinFolding`/tokenizer loader with model-cache and precision controls.
- Added output conversion to CA structure records with residue names, pLDDT,
  pTM, and backend metadata.
- Added a persistent `GPUWorkerPool` with one child process per configured
  device, request sharding, input-order restoration, and per-record failures.
- Added OOM splitting, manifests, benchmark metrics, and mock predictor coverage.
- Added opt-in real ESMFold smoke tests guarded by `RUN_REAL_ESMFOLD=1`.
- Phase 4 focused tests pass: 18 passed.
- Strict Sphinx documentation build passes with `-W`.
