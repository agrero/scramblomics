Workflows
=========

The workflow documentation will grow with each implementation phase.

Prediction
----------

Sequence records are validated before batching. Workers claim manifest entries,
run ESMFold on compatible GPU batches, write structure arrays to Zarr, and
record success or a structured failure. A retry must not overwrite a successful
artifact.

Analysis and export
-------------------

Analysis reads coordinates from Zarr and writes compact tabular results. PDB or
mmCIF files are generated only when a user requests inspection in ChimeraX or
VMD.
