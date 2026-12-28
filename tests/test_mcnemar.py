import numpy as np
import pytest
from scipy.stats import binom

from v2x.study import mcnemar_detectors


def test_counts_and_exact_p_value():
    a = np.array([1] * 30 + [1] * 12 + [0] * 3 + [0] * 5, bool)
    b = np.array([1] * 30 + [0] * 12 + [1] * 3 + [0] * 5, bool)
    res = mcnemar_detectors(a, b)
    assert (res["seul_a"], res["seul_b"], res["les_deux"], res["aucun"]) == (12, 3, 30, 5)
    assert res["p_value"] == pytest.approx(2 * binom.cdf(3, 15, 0.5))
    assert res["complementarite"] == pytest.approx(15 / 50)
    assert res["rappel_union"] == pytest.approx(45 / 50)


def test_symmetric_in_detectors():
    rng = np.random.default_rng(0)
    a, b = rng.random(200) < 0.7, rng.random(200) < 0.6
    ra, rb = mcnemar_detectors(a, b), mcnemar_detectors(b, a)
    assert ra["p_value"] == pytest.approx(rb["p_value"])
    assert (ra["seul_a"], ra["seul_b"]) == (rb["seul_b"], rb["seul_a"])


def test_identical_detectors_are_not_different():
    a = np.array([1, 0, 1, 1, 0], bool)
    res = mcnemar_detectors(a, a)
    assert res["p_value"] == 1.0 and res["complementarite"] == 0


def test_same_recall_but_different_windows_is_complementary_not_significant():
    a = np.array([1, 1, 0, 0] * 25, bool)
    b = np.array([0, 0, 1, 1] * 25, bool)
    res = mcnemar_detectors(a, b)
    assert res["p_value"] == pytest.approx(1.0) and res["complementarite"] == 1.0


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        mcnemar_detectors([True, False], [True])
    with pytest.raises(ValueError):
        mcnemar_detectors([], [])
