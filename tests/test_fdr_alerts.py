import numpy as np
import pytest

from v2x.study import fdr_alerts


def test_hand_computation():
    cal = np.arange(1, 10)  # 9 scores normaux
    r = fdr_alerts(cal, [100, 9.5, 5, 0], alpha=0.5)
    # p-valeurs conformes : 1/10, 1/10, 6/10, 10/10 ; BH à 0,5 sur m=4 : 0.125, 0.25, 0.375, 0.5
    assert r["p_valeurs"] == pytest.approx([0.1, 0.1, 0.6, 1.0])
    assert r["alertes"].tolist() == [True, True, False, False]
    assert r["p_limite"] == pytest.approx(0.1)


def test_false_discovery_rate_is_controlled():
    rng = np.random.default_rng(0)
    fdps = []
    for _ in range(200):
        cal = rng.normal(size=2000)
        normal = rng.normal(size=950)
        attacks = rng.normal(3.5, 1, size=50)
        r = fdr_alerts(cal, np.concatenate([normal, attacks]), alpha=0.1)
        a = r["alertes"]
        fdps.append(a[:950].sum() / max(1, a.sum()))
    assert np.mean(fdps) <= 0.12


def test_no_signal_gives_few_alerts():
    rng = np.random.default_rng(1)
    r = fdr_alerts(rng.normal(size=2000), rng.normal(size=500), alpha=0.05)
    assert r["n_alertes"] <= 5


def test_invalid_arguments():
    with pytest.raises(ValueError):
        fdr_alerts([1, 2], [1], alpha=0)
    with pytest.raises(ValueError):
        fdr_alerts([], [1])
