import math

from v2x.study import detection_delay_seconds


def test_delai_par_vehicule_attaquant():
    vehicle = ["a", "a", "a", "b", "b", "b", "c", "c"]
    t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0]
    is_attack = [0, 1, 1, 1, 1, 1, 0, 0]
    # l'alerte de "a" à t=0 précède son attaque : elle ne compte pas
    alerts = [1, 0, 1, 0, 0, 0, 1, 0]
    d = detection_delay_seconds(alerts, is_attack, vehicle, t).set_index("vehicule")
    assert list(d.index) == ["a", "b"]          # "c" est honnête
    assert d.loc["a", "debut_attaque"] == 1.0 and d.loc["a", "delai_s"] == 1.0
    assert math.isnan(d.loc["b", "delai_s"])    # jamais signalé


def test_ordre_temporel_respecte():
    d = detection_delay_seconds([1, 0], [1, 1], ["a", "a"], [5.0, 3.0])
    assert d.iloc[0].tolist() == ["a", 3.0, 2.0]


def test_sans_attaquant():
    assert detection_delay_seconds([0], [0], ["a"], [0.0]).empty
