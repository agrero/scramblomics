Secondary structure with pydssp
================================

The primary annotation path consumes backbone coordinate arrays directly. It
does not render PDB files as an intermediate step. Arrays are normalized to
``(batch, residues, atoms, 3)`` and validated for finite values and at least
the N, CA, and C backbone atoms.

:func:`protein_scramble.secondary_structure.annotate_backbone_batch` preserves
structure identifiers and returns one canonical label string per residue.
:func:`protein_scramble.secondary_structure.secondary_structure_counts` groups
labels into helix, sheet, turn, and coil/disorder counts. Failed or malformed
records should be retained by the caller in an error manifest; the included
annotation manifest makes successful results resumable.

The integration test fixtures contain frozen idealized backbones: a twelve-
residue alpha helix assigned as ``-HHHHHHHHHH-`` and a two-strand sheet-like
fixture assigned as ``--E-------E-``. These are small validation fixtures, not
scientific production structures.
