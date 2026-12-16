import math

from v2x.study import vehicle_alarm_rates


def test_taux_par_vehicule():
    vehicle = ["a", "a", "b", "b", "c", "c", "d"]
    is_attack = [0, 0, 0, 0, 1, 1, 1]
    alerts = [0, 1, 0, 0, 0, 1, 0]
    r = vehicle_alarm_rates(alerts, is_attack, vehicle)
    assert r["fausse_alarme"] == 0.5
    assert r["detection"] == 0.5
    assert (r["vehicules_honnetes"], r["vehicules_attaquants"]) == (2, 2)


def test_sans_attaquant_detection_nan():
    r = vehicle_alarm_rates([0, 0], [0, 0], ["a", "b"])
    assert r["fausse_alarme"] == 0.0 and math.isnan(r["detection"])
