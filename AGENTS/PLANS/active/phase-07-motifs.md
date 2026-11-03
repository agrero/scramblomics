# Phase 7 — Motif Analysis

## Goal

Detect bounded sequence motifs and calculate their position-specific secondary-structure statistics.

## Deliverables

- Motif token and window definitions.
- Efficient motif matching.
- Matching-row index output.
- Motif-position annotation joins.
- Summary statistics in Parquet.
- Small documented examples.

## Pytest requirements

Create `tests/unit/test_motif_matching.py` and `tests/unit/test_motif_statistics.py`.

Required tests:

- `test_motif_matcher_finds_overlapping_windows`
- `test_motif_matcher_respects_sequence_boundaries`
- `test_motif_matcher_returns_stable_row_ids`
- `test_motif_matcher_rejects_invalid_motif_length`
- `test_motif_statistics_aligns_residue_positions`
- `test_motif_statistics_counts_secondary_structure_labels`
- `test_motif_statistics_handles_empty_match_set`
- `test_motif_results_round_trip_through_parquet`

## Acceptance criteria

- Motif matching is bounded and cannot silently enumerate unmanageable permutations.
- Statistics are reproducible from sequence and annotation records.
- No global DataFrame state is required.

## Documentation requirement

Motif syntax, overlap and boundary behavior, stable row IDs, position joins,
empty-result behavior, and Parquet output must be documented with examples.

## Progress

- Added bounded overlapping motif matching with wildcard support and stable row
  IDs.
- Added motif aggregation, position-specific secondary-structure statistics,
  and optional Parquet output.
- Added the required unit tests and motif guide; the Parquet test explains its
  missing optional engine.
