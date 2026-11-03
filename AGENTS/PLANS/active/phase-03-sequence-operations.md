# Phase 3 — Sequence Operations

## Goal

Rebuild sequence input/output, bounded scrambling, Hamming-distance calculation, and trajectory search.

## Deliverables

- Text and Parquet sequence readers.
- Sequence writer.
- Safe chunking and permutation generation.
- Numba or vectorized Hamming-distance implementation.
- Deterministic trajectory search with explicit stopping rules.

## Pytest requirements

Create `tests/unit/test_sequence_io.py`, `tests/unit/test_scramble.py`, `tests/unit/test_distance.py`, and `tests/unit/test_trajectory.py`.

Required tests:

- `test_indexed_text_reader_preserves_sequence_ids`
- `test_sequence_reader_rejects_malformed_records`
- `test_sequence_writer_round_trip`
- `test_scrambler_preserves_unmasked_prefix_and_suffix`
- `test_scrambler_never_exceeds_declared_permutation_limit`
- `test_scrambler_is_deterministic_with_seed`
- `test_hamming_distance_counts_residue_mismatches`
- `test_hamming_distance_handles_batch_matrix`
- `test_trajectory_reaches_target_when_path_exists`
- `test_trajectory_stops_at_epoch_limit`
- `test_trajectory_reports_exhaustion`
- `test_trajectory_is_reproducible_with_seed`

## Acceptance criteria

- No unbounded factorial operation can start accidentally.
- Sequence identifiers remain stable through every format.
- Trajectories record enough information to reproduce a run.

## Documentation requirement

The sequence file formats, permutation bounds, distance semantics, trajectory
stopping rules, and runnable examples must be documented alongside the code.

## Progress

- Added FASTA and TSV readers/writers plus optional Parquet input.
- Added bounded seeded scrambling, Hamming-distance helpers, and bounded seeded
  trajectory search.
- Added the required 12 unit tests and the sequence-operations guide.
