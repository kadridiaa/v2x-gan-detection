import numpy as np
import pytest

from v2x.study import cusum_alerts


def test_persistent_small_excess_triggers_but_single_spike_does_not():
    scores = [0.5, 2.8, 0.0, 0.0, 0.0, 1.6, 1.6, 1.6, 1.6, 1.6]
    a = cusum_alerts(scores, ["v"] * 10, ref=1.0, h=2.0)
    assert not a[:8].any()          # pic isolé : S = 1,8 puis redescend à 0
    assert a[8]                     # excès de 0,6 répété : 0,6 ; 1,2 ; 1,8 ; 2,4 > 2


def test_state_is_per_vehicle_and_resets_after_alert():
    scores = [2.0, 2.0, 2.0, 2.0, 2.0]
    vehicles = ["a", "b", "a", "b", "a"]
    a = cusum_alerts(scores, vehicles, ref=1.0, h=1.5)
    assert a.tolist() == [False, False, True, True, False]


def test_catches_slow_drift_with_few_false_alarms():
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 1, 200)
    attack = rng.normal(1.0, 1, 40)
    scores = np.r_[honest, attack]
    veh = ["v"] * len(scores)
    cus = cusum_alerts(scores, veh, ref=0.5, h=5.0)
    assert cus[200:].sum() >= 2
    assert cus[:200].sum() <= 1


def test_validation():
    with pytest.raises(ValueError):
        cusum_alerts([1.0], ["v"], ref=0, h=0)
