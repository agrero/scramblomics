Record schemas
==============

The records below are stable hand-off contracts between pipeline stages. They
are immutable dataclasses, validate at construction time, and serialize to
JSON-compatible dictionaries with :func:`protein_scramble.serialization.to_dict`.

SequenceRecord
--------------

``sequence_id`` is a required stable identifier. ``sequence`` is a required
one-letter amino-acid sequence; standard residues plus ``X`` are accepted and
normalized to uppercase. ``source_metadata`` and ``parent_id`` provide optional
provenance.

Example::

   record = SequenceRecord("seq-1", "acde", {"source": "fixture"})
   assert record.sequence == "ACDE"

StructureRecord
---------------

``coordinates`` contains one ``(x, y, z)`` tuple per atom. ``atom_names``,
``residue_names``, ``residue_indices``, and ``chain_ids`` must have exactly the
same number of entries as the coordinates. ``plddt`` is optional and contains
one value per unique chain/residue pair; ``ptm`` is optional and lies in
``[0, 1]``. For ESMFold predictions, coordinates contain all valid named
heavy atoms; padded atom slots are not represented as coordinate rows.
``ca_coordinates`` and ``backbone_coordinates`` derive residue-aligned CA and
N/CA/C/O views, raising a validation error when a required atom is missing.

Example::

   structure = StructureRecord(
       "structure-1", "seq-1", ((0, 0, 0),),
       ("CA",), ("ALA",), (1,), ("A",),
   )

PredictionManifestEntry
-----------------------

``status`` is ``pending``, ``success``, or ``failure``. Successful entries
require ``output_path``; failed entries require ``error_message``. This makes
resume and failure accounting explicit without inspecting generated structures.

Example::

   pending = PredictionManifestEntry("seq-1", "pending")
   success = PredictionManifestEntry("seq-1", "success", output_path="seq-1.zarr")

SecondaryStructureRecord and MotifResult
----------------------------------------

``SecondaryStructureRecord.labels`` is one pydssp-compatible label per residue.
``MotifResult`` records a motif, its zero-based start position, and the
sequence identifiers that matched it.
