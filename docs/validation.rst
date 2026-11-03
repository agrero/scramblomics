Validation and retirement
=========================

The fixture pipeline in :mod:`protein_scramble.fixture_pipeline` exercises the
sequence-to-prediction-to-annotation-to-export path with the mock predictor and
a deterministic fake annotation backend. It writes manifests and selected PDB
files into a caller-owned temporary directory and can be run again without
changing successful prediction entries.

:func:`protein_scramble.legacy_comparison.compare_legacy_behavior` produces
explicit missing, added, unchanged, and changed identifier categories. Legacy
modules should not be removed until this comparison evidence and selected
viewer inspection have been recorded.
