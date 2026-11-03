Validation
==========

The fixture pipeline in :mod:`protein_scramble.fixture_pipeline` exercises the
sequence-to-prediction-to-annotation-to-export path with the mock predictor and
a deterministic fake annotation backend. It writes manifests and selected PDB
files into a caller-owned temporary directory and can be run again without
changing successful prediction entries.

The validation scope is the rewritten pipeline and its deterministic fixtures.
Legacy implementation modules are intentionally not part of the public
package or validation path.
