Architecture
============

The rewrite is organized around explicit records and stage boundaries:

* :class:`protein_scramble.models.SequenceRecord` is the canonical sequence
  input and identity-bearing unit.
* ESMFold is the initial structure-prediction backend. Prediction manifests
  make pending, successful, and failed work resumable.
* Structure coordinates are stored losslessly in Zarr. Parquet is reserved for
  tabular metadata and analysis results.
* pydssp operates directly on coordinates for secondary-structure assignment.
* Export adapters materialize PDB or mmCIF on demand for ChimeraX and VMD;
  visualization is a consumer of canonical data, not a second storage model.

The package core remains dependency-light so metadata validation and tests can
run on CPU-only machines.
