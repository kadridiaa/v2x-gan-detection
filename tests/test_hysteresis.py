import numpy as np
import pytest

from v2x.study import alert_episodes, hysteresis_alerts


def test_oscillating_score_gives_one_episode_instead_of_many():
    scores = np.array([0.1, 0.8, 0.6, 0.8, 0.6, 0.8, 0.2, 0.1])
    vehicle = np.zeros(8, dtype=int)
    plain = scores > 0.7
    hyst = hysteresis_alerts(scores, vehicle, high=0.7, low=0.4)
    assert alert_episodes(plain, vehicle) == 3
    assert hyst.tolist() == [False, True, True, True, True, True, False, False]
    assert alert_episodes(hyst, vehicle) == 1


def test_vehicles_have_separate_states():
    scores = np.array([0.9, 0.5, 0.5])
    vehicle = np.array([1, 2, 1])
    assert hysteresis_alerts(scores, vehicle, high=0.7, low=0.4).tolist() == [True, False, True]
    assert alert_episodes([True, True, True], vehicle) == 2


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        hysteresis_alerts([0.1], [0], high=0.4, low=0.4)
