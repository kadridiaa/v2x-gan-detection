import numpy as np
import pytest

from v2x.study import false_alarms_per_hour


def test_one_percent_per_second_is_36_per_hour():
    scores = np.r_[np.zeros(99), 1.0, np.full(10, 5.0)]
    y = np.array(["aucune"] * 100 + ["rejeu"] * 10)
    assert false_alarms_per_hour(scores, y, thr=0.5) == pytest.approx(36.0)


def test_scales_with_window_and_fleet():
    scores = np.r_[np.zeros(99), 1.0]
    y = np.array(["aucune"] * 100)
    base = false_alarms_per_hour(scores, y, thr=0.5)
    assert false_alarms_per_hour(scores, y, thr=0.5, window_s=2.0) == pytest.approx(base / 2)
    assert false_alarms_per_hour(scores, y, thr=0.5, n_vehicles=10) == pytest.approx(base * 10)


def test_attacks_do_not_count_as_false_alarms():
    scores = np.r_[np.zeros(50), np.full(50, 9.0)]
    y = np.array(["aucune"] * 50 + ["position"] * 50)
    assert false_alarms_per_hour(scores, y, thr=1.0) == 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        false_alarms_per_hour([1.0], ["rejeu"], thr=0.5)
    with pytest.raises(ValueError):
        false_alarms_per_hour([1.0], ["aucune"], thr=0.5, window_s=0)
