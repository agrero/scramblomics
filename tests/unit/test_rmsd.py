import numpy as np

from protein_scramble.structure_analysis import rmsd_matrix


def test_rmsd_matrix_is_symmetric_with_zero_diagonal():
    first = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    second = first + 4
    matrix = rmsd_matrix(np.stack((first, second)))
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0)
