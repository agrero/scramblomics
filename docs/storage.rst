Storage, analysis, and export
==============================

Zarr storage
------------

:class:`protein_scramble.storage.ZarrStructureStore` is the canonical lossless
coordinate store. Coordinates are kept as float32 in one chunked array and
variable-length structures are located with an offsets array. Reading selected
IDs slices only those coordinate ranges. A JSON index carries identifiers and
atom/residue metadata without duplicating coordinates.

Parquet metadata
----------------

Tabular metadata and analysis results use Parquet when a local engine such as
pyarrow is installed. The coordinate store remains Zarr; PDB and mmCIF are
interchange formats only.

Analysis and viewers
--------------------

:func:`protein_scramble.structure_analysis.pairwise_distances` and
:func:`protein_scramble.structure_analysis.rmsd_matrix` operate directly on
arrays. Selected structures can be rendered on demand with
:func:`protein_scramble.structure_export.write_pdb` or ordered trajectory frames
with :func:`protein_scramble.structure_export.write_multimodel_pdb`. The output
is suitable for inspection in ChimeraX or VMD and is never the canonical store.
