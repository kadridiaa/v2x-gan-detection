import numpy as np
import pytest

from v2x.study import alert_precision


def test_precision_on_test_set():
    y = np.array(["aucune"] * 4 + ["position_constante"] * 2)
    scores = np.array([0.1, 0.2, 0.9, 0.1, 0.8, 0.95])
    assert alert_precision(scores, y, 0.5) == pytest.approx(2 / 3)


def test_rare_attacks_lower_precision():
    # rappel 1, fausses alarmes 1/4 : avec 1 % d'attaques, la plupart des alertes sont fausses
    y = np.array(["aucune"] * 4 + ["position_constante"] * 2)
    scores = np.array([0.1, 0.2, 0.9, 0.1, 0.8, 0.95])
    expected = 0.01 / (0.01 + 0.25 * 0.99)
    assert alert_precision(scores, y, 0.5, prevalence=0.01) == pytest.approx(expected)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        alert_precision(np.array([0.1]), np.array(["aucune"]), 0.5)
    with pytest.raises(ValueError):
        alert_precision(np.array([0.1, 0.9]), np.array(["aucune", "position_constante"]), 0.5, prevalence=1)
