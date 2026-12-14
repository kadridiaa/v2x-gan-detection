import numpy as np
import pytest

from v2x.simulate import ATTACKS
from v2x.study import detection_delay, recall_at_fpr, recall_intervals, wilson_interval


def test_wilson_matches_reference_value_and_stays_in_bounds():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.490, abs=1e-3) and high == pytest.approx(0.943, abs=1e-3)
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(20, 20)[1] == 1.0


def test_interval_narrows_with_more_windows():
    small, large = wilson_interval(5, 10), wilson_interval(500, 1000)
    assert large[1] - large[0] < small[1] - small[0]


def test_invalid_counts_are_rejected():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


def test_recall_intervals_only_lists_present_attacks():
    a = ATTACKS[0]
    r = recall_intervals(np.array([0.9, 0.1, 0.8, 0.2]), np.array([a, a, a, "aucune"]), thr=0.5)
    assert list(r.index) == [a]
    assert r.loc[a, "n"] == 3 and r.loc[a, "bas"] < r.loc[a, "rappel"] < r.loc[a, "haut"]


def test_detection_delay_counts_attack_windows_before_first_alert():
    vehicle = np.array([1, 1, 1, 2, 2, 3])
    attack = np.array([0, 1, 1, 1, 1, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.9])
    d = detection_delay(scores, attack, vehicle, thr=0.5)
    assert d[1] == 1  # l'alerte sur la fenêtre honnête ne compte pas
    assert np.isnan(d[2])  # jamais détecté
    assert 3 not in d.index  # véhicule honnête


def test_accepting_more_false_alarms_increases_recall():
    rng = np.random.default_rng(0)
    y = np.array(["aucune"] * 5000 + [ATTACKS[0]] * 5000)
    s = np.concatenate([rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)])
    r = recall_at_fpr(rng.normal(0, 1, 20000), s, y)
    assert r.rappel.is_monotonic_increasing
    assert r.loc[0.05, "faux positifs mesurés"] == pytest.approx(0.05, abs=0.015)
