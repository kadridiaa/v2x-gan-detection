import numpy as np
import pytest

from v2x.study import benign_drift


def test_same_distribution_keeps_false_alarm_rate_and_no_drift():
    rng = np.random.default_rng(0)
    r = benign_drift(rng.normal(size=20_000), rng.normal(size=20_000), fpr=0.01)
    assert r["fausses_alarmes_observees"] == pytest.approx(0.01, abs=0.003)
    assert not r["derive"]
    assert r["nouveau_seuil"] == pytest.approx(r["seuil"], abs=0.1)


def test_shifted_benign_scores_raise_false_alarms_and_flag_drift():
    rng = np.random.default_rng(1)
    r = benign_drift(rng.normal(size=20_000), rng.normal(0.5, 1, size=20_000), fpr=0.01)
    assert r["fausses_alarmes_observees"] > 0.03
    assert r["derive"] and r["ks_pvalue"] < 1e-6
    assert r["nouveau_seuil"] > r["seuil"]      # il faut remonter le seuil


def test_harmless_shift_downwards_is_not_flagged():
    # Les scores normaux baissent : le test KS voit la différence, mais il n'y a pas plus de
    # fausses alarmes, donc pas de recalibration urgente.
    rng = np.random.default_rng(2)
    r = benign_drift(rng.normal(size=20_000), rng.normal(-0.5, 1, size=20_000), fpr=0.01)
    assert r["ks_pvalue"] < 1e-6
    assert r["fausses_alarmes_observees"] < 0.01
    assert not r["derive"]


def test_rejects_too_few_scores_and_bad_fpr():
    with pytest.raises(ValueError):
        benign_drift(np.arange(5), np.arange(50))
    with pytest.raises(ValueError):
        benign_drift(np.arange(50), np.arange(50), fpr=1.5)
