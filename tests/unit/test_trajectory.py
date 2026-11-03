from protein_scramble.models import TrajectoryStatus
from protein_scramble.trajectory import find_trajectory


def test_trajectory_reaches_target_when_path_exists():
    result = find_trajectory("AAAA", "BBBB", max_epochs=4, seed=2)
    assert result.status is TrajectoryStatus.COMPLETE
    assert result.path[-1] == "BBBB"


def test_trajectory_stops_at_epoch_limit():
    result = find_trajectory("AAAA", "BBBB", max_epochs=2, seed=2)
    assert result.status is TrajectoryStatus.PARTIAL
    assert len(result.path) == 3


def test_trajectory_reports_exhaustion():
    result = find_trajectory("AAA", "AAAA", max_epochs=4)
    assert result.status is TrajectoryStatus.FAILED


def test_trajectory_is_reproducible_with_seed():
    first = find_trajectory("ABCDE", "EDCBA", max_epochs=5, seed=7)
    second = find_trajectory("ABCDE", "EDCBA", max_epochs=5, seed=7)
    assert first == second
