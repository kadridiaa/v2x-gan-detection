import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from v2x.study import benign_tail_scores, ensemble_scores


def test_tail_scores_are_empirical_p_values():
    cal = np.arange(1, 100, dtype=float)  # 99 scores normaux : 1..99
    p = benign_tail_scores(cal, np.array([0.0, 50.0, 1000.0]))
    assert p[0] == pytest.approx(1.0)
    assert p[1] == pytest.approx(51 / 100)
    assert p[2] == pytest.approx(1 / 100)


def test_ensemble_keeps_good_detector_despite_noise():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(2000), np.ones(200)]
    good = rng.normal(y * 3, 1)
    noise = rng.normal(0, 1, y.size) * 100  # autre échelle, aucune information
    cal_good, cal_noise = rng.normal(0, 1, 3000), rng.normal(0, 1, 3000) * 100
    s = ensemble_scores([cal_good, cal_noise], [good, noise])
    assert roc_auc_score(y, s) > 0.9
    assert roc_auc_score(y, s) > roc_auc_score(y, noise) + 0.3


def test_threshold_controls_false_alarms():
    rng = np.random.default_rng(1)
    cals = [rng.normal(0, 1, 5000), rng.exponential(1, 5000)]
    new_benign = [rng.normal(0, 1, 20000), rng.exponential(1, 20000)]
    s = ensemble_scores(cals, new_benign)
    assert (s >= 2).mean() <= 0.015


def test_bad_inputs():
    with pytest.raises(ValueError):
        ensemble_scores([np.ones(3)], [])
    with pytest.raises(ValueError):
        benign_tail_scores([], [1.0])
