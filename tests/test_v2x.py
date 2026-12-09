import numpy as np

from v2x.features import COLS, WINDOW, consistency, windows
from v2x.models import ConditionalWGAN, RuleDetector, SupervisedDetector
from v2x.simulate import simulate


def small():
    return simulate(n_vehicles=24, n_msg=500, seed=5)


def test_vehicles_stay_on_site_and_honest_messages_are_consistent():
    df = small()
    assert df.x_reel.between(0, 300).all() and df.y_reel.between(0, 200).all()
    c = consistency(df)
    honest = c[c.attaque == "aucune"]
    assert honest.err_deplacement.median() < 0.6  # bruit GNSS seul


def test_window_shape_and_labels():
    X, y, veh = windows(small())
    assert X.shape[1:] == (WINDOW, len(COLS) + 2)
    assert set(y) - {"aucune"}  # il y a des attaques


def test_rules_catch_random_positions():
    X, y, _ = windows(small())
    det = RuleDetector().fit(X[y == "aucune"])
    s = det.score(X)
    thr = np.quantile(det.score(X[y == "aucune"]), 0.99)
    assert (s[y == "position_aleatoire"] > thr).mean() > 0.9


def test_cgan_samples_have_right_shape_and_are_non_negative():
    X, y, _ = windows(small())
    att = y != "aucune"
    labels = np.unique(y[att], return_inverse=True)[1]
    g = ConditionalWGAN(int(labels.max()) + 1).fit(X[att], labels, epochs=5)
    s = g.sample(0, 10)
    assert s.shape == (10,) + X.shape[1:] and (s >= 0).all()


def test_evasion_lowers_scores():
    X, y, _ = windows(small())
    lab = (y != "aucune").astype(int)
    det = SupervisedDetector().fit(X, lab, epochs=10)
    att = X[lab == 1]
    assert det.score(det.evade(att, 0.5)).mean() < det.score(att).mean()
