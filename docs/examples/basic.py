"""CPU-only documentation example using a tiny in-memory fixture."""

from protein_scramble import SequenceRecord, hamming_distance, scramble_sequence

records = (SequenceRecord("example", "ACDE"),)
variants = scramble_sequence(records[0].sequence, (1, 2), max_permutations=2, seed=3)
distance = hamming_distance(records[0].sequence, variants[0])

print(records[0].sequence_id, variants, distance)
