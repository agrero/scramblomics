"""Coordinate-only structural metrics."""

import numpy as np


def pairwise_distances(coordinates: np.ndarray) -> np.ndarray:
    """Return the condensed upper-triangle Euclidean distance vector."""

    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("coordinates must have shape (n_atoms, 3)")
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    matrix = np.sqrt(np.sum(differences * differences, axis=-1))
    return matrix[np.triu_indices(len(coordinates), k=1)]


def rmsd_matrix(structures: np.ndarray) -> np.ndarray:
    """Return a centered, best-fit RMSD matrix for equal-shaped structures."""

    structures = np.asarray(structures, dtype=float)
    if structures.ndim != 3 or structures.shape[2] != 3:
        raise ValueError("structures must have shape (n_structures, n_atoms, 3)")
    centered = structures - structures.mean(axis=1, keepdims=True)
    result = np.zeros((len(centered), len(centered)), dtype=float)
    for i in range(len(centered)):
        for j in range(i):
            covariance = centered[i].T @ centered[j]
            left, _, right = np.linalg.svd(covariance)
            rotation = left @ right
            if np.linalg.det(rotation) < 0:
                left[:, -1] *= -1
                rotation = left @ right
            aligned = centered[i] @ rotation
            value = float(np.sqrt(np.mean(np.sum((aligned - centered[j]) ** 2, axis=1))))
            result[i, j] = result[j, i] = value
    return result
