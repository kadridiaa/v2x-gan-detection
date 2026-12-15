import numpy as np
import pytest

from v2x.study import k_of_m_alerts


def test_isolated_hit_is_ignored_and_burst_is_kept():
    scores = np.array([0.9, 0.1, 0.1, 0.9, 0.9, 0.1])
    vehicle = np.zeros(6, dtype=int)
    assert k_of_m_alerts(scores, vehicle, 0.5, k=2, m=3).tolist() == [False, False, False, False, True, True]


def test_windows_of_different_vehicles_are_not_mixed():
    scores = np.array([0.9, 0.9])
    vehicle = np.array([1, 2])
    assert not k_of_m_alerts(scores, vehicle, 0.5, k=2, m=2).any()


def test_one_of_one_matches_plain_threshold():
    rng = np.random.default_rng(0)
    s, v = rng.random(50), rng.integers(0, 4, 50)
    assert (k_of_m_alerts(s, v, 0.7, k=1, m=1) == (s > 0.7)).all()


def test_invalid_k():
    with pytest.raises(ValueError):
        k_of_m_alerts([0.1], [0], 0.5, k=4, m=3)
