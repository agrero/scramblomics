"""Deterministic bounded paths through sequence space."""

import random

from .models import SequenceTrajectory, TrajectoryStatus


def find_trajectory(
    start: str,
    target: str,
    *,
    max_epochs: int,
    seed: int | None = None,
) -> SequenceTrajectory:
    """Change one mismatched residue per epoch until target or the bound.

    Mismatched positions are shuffled with ``seed`` and then corrected in that
    order. Unequal-length inputs cannot be completed and report ``FAILED``;
    equal-length inputs report ``PARTIAL`` when ``max_epochs`` is too small.
    """

    if max_epochs < 0:
        raise ValueError("max_epochs must be non-negative")
    if len(start) != len(target):
        return SequenceTrajectory(
            start, target, (start,), (float("inf"),), TrajectoryStatus.FAILED, seed
        )
    positions = [index for index, (left, right) in enumerate(zip(start, target)) if left != right]
    random.Random(seed).shuffle(positions)
    path = [start]
    distances = [len(positions)]
    current = list(start)
    for position in positions[:max_epochs]:
        current[position] = target[position]
        path.append("".join(current))
        distances.append(sum(a != b for a, b in zip(current, target)))
    status = TrajectoryStatus.COMPLETE if path[-1] == target else TrajectoryStatus.PARTIAL
    return SequenceTrajectory(start, target, tuple(path), tuple(distances), status, seed)
