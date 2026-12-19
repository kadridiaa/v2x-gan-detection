import numpy as np
import pytest
from sklearn.metrics import roc_curve

from v2x.study import low_fpr_auc


def _data(seed=0, n=4_000):
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < 0.3, "rejeu", "aucune")
    scores = rng.normal(0, 1, n) + 1.5 * (y != "aucune")
    return scores, y


def test_matches_mcclish_formula():
    scores, y = _data()
    attack = (y != "aucune").astype(int)
    fpr, tpr, _ = roc_curve(attack, scores)
    m = 0.05
    stop = np.searchsorted(fpr, m, "right")
    x = np.r_[fpr[:stop], m]
    t = np.r_[tpr[:stop], np.interp(m, fpr, tpr)]
    pauc = np.trapezoid(t, x)
    lo, hi = m**2 / 2, m
    assert low_fpr_auc(scores, y, m) == pytest.approx(0.5 * (1 + (pauc - lo) / (hi - lo)))


def test_random_and_perfect_scores():
    rng = np.random.default_rng(1)
    y = np.where(rng.random(20_000) < 0.5, "faux_message", "aucune")
    assert low_fpr_auc(rng.random(y.size), y, 0.1) == pytest.approx(0.5, abs=0.03)
    assert low_fpr_auc((y != "aucune").astype(float), y, 0.01) == pytest.approx(1.0)


def test_lower_than_global_auc_for_overlapping_scores():
    scores, y = _data(2)
    assert low_fpr_auc(scores, y, 0.01) < low_fpr_auc(scores, y, 1.0)


def test_errors():
    scores, y = _data()
    with pytest.raises(ValueError):
        low_fpr_auc(scores, y, 0)
    with pytest.raises(ValueError):
        low_fpr_auc(scores[:3], np.array(["aucune"] * 3))
