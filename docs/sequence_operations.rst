Sequence operations
===================

Input and output
----------------

FASTA is the primary interchange format. The reader preserves the first token
of each header as ``sequence_id`` and joins multiline sequence records.
Two-column TSV input/output is available for lightweight indexed datasets;
Parquet input is optional and requires a local pandas parquet engine.

Scrambling
----------

:func:`protein_scramble.scramble.scramble_sequence` accepts explicit mutable
positions and a hard maximum number of returned permutations. Positions outside
that mask are unchanged, and a seed makes sampling reproducible. The function
never constructs the full factorial permutation set just to enforce the bound.

Distances and trajectories
--------------------------

The Hamming helpers calculate residue mismatch counts for individual sequences,
batches, or pairwise matrices. :func:`protein_scramble.trajectory.find_trajectory`
corrects one mismatch per epoch, records every intermediate sequence and
distance, and reports ``complete``, ``partial``, or ``failed`` status when the
epoch bound or sequence lengths prevent completion.
