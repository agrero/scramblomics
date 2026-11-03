Motif analysis
==============

:func:`protein_scramble.motifs.find_motif_matches` scans bounded windows and
retains overlapping matches. The optional ``X`` motif token matches any
residue. Each match receives a stable ``sequence_id:start_position`` row ID,
so results do not depend on DataFrame row order.

:func:`protein_scramble.motifs.motif_position_statistics` joins matches to
secondary-structure records by sequence ID and counts labels by motif-relative
position. Missing annotations are ignored explicitly, and an empty match set
returns an empty result. Match rows can be written to Parquet when a local
Parquet engine is installed.
