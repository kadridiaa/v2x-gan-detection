import numpy as np
import pytest

from v2x.study import threshold_at_fpr, threshold_interval


def test_interval_contains_the_threshold():
    b = np.random.default_rng(0).normal(size=5_000)
    low, high = threshold_interval(b, fpr=0.01)
    assert low <= threshold_at_fpr(b, 0.01) <= high
    # vrai quantile 99 % d'une loi normale : 2,326
    assert low < 2.326 < high


def test_more_calibration_messages_give_a_tighter_threshold():
    rng = np.random.default_rng(1)
    small = threshold_interval(rng.normal(size=300), fpr=0.01)
    big = threshold_interval(rng.normal(size=30_000), fpr=0.01)
    assert big[1] - big[0] < small[1] - small[0]


def test_reproducible_with_seed():
    b = np.random.default_rng(2).normal(size=1_000)
    assert threshold_interval(b, seed=3) == threshold_interval(b, seed=3)


def test_bad_arguments():
    b = np.arange(10.0)
    with pytest.raises(ValueError):
        threshold_interval(b, fpr=0)
    with pytest.raises(ValueError):
        threshold_interval(b[:1])
    with pytest.raises(ValueError):
        threshold_interval(b, n_boot=5)
