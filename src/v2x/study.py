"""Étude : 1) détecteurs non supervisés, 2) augmentation par GAN conditionnel quand les attaques
étiquetées sont rares, 3) robustesse à une attaque d'évasion et entraînement adverse.

Découpage par véhicule (70 % apprentissage, 30 % test) : aucun véhicule n'est vu des deux côtés.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .features import windows
from .models import (AutoencoderDetector, ConditionalWGAN, GANDetector, IForestDetector, RuleDetector,
                     SupervisedDetector)
from .simulate import ATTACKS, simulate


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float = 0.01) -> float:
    return float(np.quantile(benign_scores, 1 - fpr))


def threshold_interval(benign_scores: np.ndarray, fpr: float = 0.01, n_boot: int = 500,
                       alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Intervalle bootstrap du seuil d'alerte réglé sur `fpr` fausses alarmes.

    Avec peu de messages bénins de calibration, le quantile extrême est instable :
    l'intervalle dit si le seuil (et donc le taux réel de fausses alarmes) est fiable."""
    b = np.asarray(benign_scores, dtype=float)
    if not 0 < fpr < 1 or not 0 < alpha < 1:
        raise ValueError("fpr et alpha doivent être dans ]0, 1[")
    if len(b) < 2 or n_boot < 10:
        raise ValueError("il faut au moins 2 scores bénins et 10 tirages")
    rng = np.random.default_rng(seed)
    thr = np.quantile(b[rng.integers(0, len(b), (n_boot, len(b)))], 1 - fpr, axis=1)
    low, high = np.quantile(thr, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def recall_by_attack(scores, y, thr) -> dict:
    return {a: float((scores[y == a] > thr).mean()) for a in ATTACKS if (y == a).any()}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de Wilson à 95 % d'une proportion k/n (reste valable près de 0 et de 1)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("il faut n > 0 et 0 <= k <= n")
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def recall_intervals(scores, y, thr) -> pd.DataFrame:
    """Rappel par attaque avec effectif et intervalle à 95 %.

    Les fenêtres d'un même véhicule se ressemblent : l'incertitude réelle est plus large que l'intervalle."""
    rows = {}
    for a in ATTACKS:
        n = int((y == a).sum())
        if n:
            k = int((scores[y == a] > thr).sum())
            low, high = wilson_interval(k, n)
            rows[a] = {"n": n, "rappel": k / n, "bas": low, "haut": high}
    return pd.DataFrame(rows).T


def detection_delay(scores, is_attack, vehicle, thr) -> pd.Series:
    """Nombre de fenêtres d'attaque reçues avant la première alerte, par véhicule attaquant.

    Les fenêtres sont dans l'ordre du temps. 0 = alerte dès la première fenêtre ; NaN = jamais détecté."""
    df = pd.DataFrame({"v": np.asarray(vehicle), "att": np.asarray(is_attack).astype(bool),
                       "alert": np.asarray(scores) > thr})
    df = df[df.att]
    return df.groupby("v").alert.apply(lambda a: float(np.argmax(a.to_numpy())) if a.any() else np.nan).rename("delai")


def k_of_m_alerts(scores, vehicle, thr, k: int = 2, m: int = 3) -> np.ndarray:
    """Alerte seulement si au moins k des m dernières fenêtres d'un même véhicule dépassent le seuil.

    Une fenêtre isolée au-dessus du seuil (bruit GPS, message perdu) ne déclenche plus rien :
    on échange un peu de délai de détection contre moins de fausses alarmes."""
    if not 1 <= k <= m:
        raise ValueError("il faut 1 <= k <= m")
    df = pd.DataFrame({"v": np.asarray(vehicle), "hit": (np.asarray(scores) > thr).astype(int)})
    count = df.groupby("v").hit.transform(lambda h: h.rolling(m, min_periods=1).sum())
    return (count >= k).to_numpy()


def cusum_alerts(scores, vehicle, ref: float, h: float) -> np.ndarray:
    """Détection séquentielle CUSUM par véhicule : on cumule l'excès des scores au-dessus
    d'un niveau de référence `ref` (S = max(0, S + score - ref)) et on alerte quand la somme
    dépasse `h`, puis on repart de zéro.

    Contrairement à un seuil fenêtre par fenêtre, une attaque discrète mais persistante
    (scores un peu au-dessus de la normale pendant plusieurs fenêtres) finit par déclencher,
    alors qu'un pic isolé reste sous `h`. Choisir `ref` vers le haut de la distribution des
    scores honnêtes (par exemple leur quantile 90 %) et `h` selon le taux de fausses alarmes
    accepté. Les fenêtres doivent être dans l'ordre du temps pour chaque véhicule."""
    if h <= 0:
        raise ValueError("h doit être strictement positif")
    scores = np.asarray(scores, dtype=float)
    vehicle = np.asarray(vehicle)
    alerts = np.zeros(len(scores), dtype=bool)
    state: dict = {}
    for i, (v, x) in enumerate(zip(vehicle, scores)):
        s = max(0.0, state.get(v, 0.0) + x - ref)
        if s > h:
            alerts[i] = True
            s = 0.0
        state[v] = s
    return alerts


def hysteresis_alerts(scores, vehicle, high: float, low: float) -> np.ndarray:
    """Alerte à hystérésis par véhicule : l'alerte s'allume quand le score dépasse `high`
    et ne s'éteint que lorsqu'il repasse sous `low` (< `high`).

    Avec un seul seuil, un score qui oscille autour de lui fait clignoter l'alerte
    (allumée, éteinte, allumée...) et l'opérateur reçoit une rafale d'alertes pour une
    seule attaque. Ici une attaque donne un seul épisode continu. Les fenêtres doivent
    être dans l'ordre du temps pour chaque véhicule."""
    if not low < high:
        raise ValueError("il faut low < high")
    scores = np.asarray(scores, dtype=float)
    vehicle = np.asarray(vehicle)
    alerts = np.zeros(len(scores), dtype=bool)
    on: dict = {}
    for i, (v, x) in enumerate(zip(vehicle, scores)):
        state = on.get(v, False)
        if state and x < low:
            state = False
        elif not state and x > high:
            state = True
        alerts[i] = on[v] = state
    return alerts


def alert_episodes(alerts, vehicle) -> int:
    """Nombre d'épisodes d'alerte (passages de « éteinte » à « allumée ») sur tous les véhicules."""
    df = pd.DataFrame({"v": np.asarray(vehicle), "a": np.asarray(alerts, dtype=bool)})
    prev = df.groupby("v").a.shift(fill_value=False).astype(bool)
    return int((df.a & ~prev).sum())


def vehicle_alarm_rates(alerts, is_attack, vehicle) -> dict:
    """Taux vus par l'opérateur, à l'échelle du véhicule plutôt que de la fenêtre.

    - fausse_alarme : part des véhicules honnêtes ayant reçu au moins une alerte ;
    - detection : part des véhicules attaquants ayant reçu au moins une alerte.
    Un véhicule est attaquant s'il a au moins une fenêtre d'attaque."""
    df = pd.DataFrame({"v": np.asarray(vehicle), "att": np.asarray(is_attack).astype(bool),
                       "alert": np.asarray(alerts).astype(bool)})
    per_v = df.groupby("v").agg(att=("att", "any"), alert=("alert", "any"))
    honest, attackers = per_v[~per_v.att], per_v[per_v.att]
    return {"fausse_alarme": float(honest.alert.mean()) if len(honest) else float("nan"),
            "detection": float(attackers.alert.mean()) if len(attackers) else float("nan"),
            "vehicules_honnetes": int(len(honest)), "vehicules_attaquants": int(len(attackers))}


def detection_delay_seconds(alerts, is_attack, vehicle, t) -> pd.DataFrame:
    """Délai de détection en secondes par véhicule attaquant : temps entre sa première
    fenêtre d'attaque et la première alerte levée à partir de ce moment.

    Variante de `detection_delay` (qui compte des fenêtres à partir des scores) : elle
    prend des alertes déjà décidées, par exemple celles de `k_of_m_alerts`, et des
    horodatages, ce qui donne un délai comparable entre réglages. Une ligne par véhicule attaquant (délai en
    secondes, NaN s'il n'a jamais été signalé pendant ou après son attaque)."""
    df = pd.DataFrame({"v": np.asarray(vehicle), "att": np.asarray(is_attack).astype(bool),
                       "alert": np.asarray(alerts).astype(bool), "t": np.asarray(t, dtype=float)})
    rows = []
    for v, g in df.sort_values("t").groupby("v", sort=True):
        if not g.att.any():
            continue
        start = g.t[g.att].iloc[0]
        hits = g.t[g.alert & (g.t >= start)]
        rows.append({"vehicule": v, "debut_attaque": start,
                     "delai_s": float(hits.iloc[0] - start) if len(hits) else float("nan")})
    return pd.DataFrame(rows, columns=["vehicule", "debut_attaque", "delai_s"])


def alert_precision(scores, y, thr, prevalence: float | None = None) -> float:
    """Part des alertes qui sont de vraies attaques, au seuil `thr`.

    Sans `prevalence`, c'est la précision mesurée sur le jeu de test. Avec
    `prevalence` (part de fenêtres attaquées attendue sur la route, souvent bien
    plus faible qu'en test), on la recalcule à partir du rappel et du taux de
    fausses alarmes : TPR·π / (TPR·π + FPR·(1-π))."""
    scores, y = np.asarray(scores), np.asarray(y)
    attack = y != "aucune"
    if not attack.any() or attack.all():
        raise ValueError("il faut des fenêtres normales et des fenêtres attaquées")
    alert = scores > thr
    if prevalence is None:
        return float(attack[alert].mean()) if alert.any() else float("nan")
    if not 0 < prevalence < 1:
        raise ValueError("prevalence doit être dans ]0, 1[")
    tpr, fpr = alert[attack].mean(), alert[~attack].mean()
    den = tpr * prevalence + fpr * (1 - prevalence)
    return float(tpr * prevalence / den) if den > 0 else float("nan")


def recall_at_fpr(benign_cal, scores, y, fprs=(0.001, 0.01, 0.05)) -> pd.DataFrame:
    """Compromis fausses alarmes / détection : seuil calibré pour chaque taux visé, puis mesuré sur le test.

    Le taux réel de faux positifs est mesuré sur le trafic honnête de test : il peut s'écarter du taux visé."""
    scores, y = np.asarray(scores), np.asarray(y)
    att = y != "aucune"
    rows = {}
    for f in fprs:
        thr = threshold_at_fpr(np.asarray(benign_cal), f)
        rows[f] = {"faux positifs mesurés": float((scores[~att] > thr).mean()), "rappel": float((scores[att] > thr).mean())}
    return pd.DataFrame(rows).T.rename_axis("taux visé")


def low_fpr_auc(scores, y, max_fpr: float = 0.01) -> float:
    """AUC partielle limitée aux taux de fausses alarmes <= `max_fpr`, standardisée
    (correction de McClish, comme scikit-learn) : 0,5 = hasard, 1 = parfait.

    Sur la route, seuls les seuils à très peu de fausses alarmes sont utilisables :
    deux détecteurs à AUC globale égale peuvent être très différents dans cette zone.
    Toute fenêtre non « aucune » compte comme attaque."""
    if not 0 < max_fpr <= 1:
        raise ValueError("max_fpr doit être dans ]0, 1]")
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    attack = (y != "aucune").astype(int)
    if attack.min() == attack.max():
        raise ValueError("il faut des fenêtres normales et des fenêtres attaquées")
    return float(roc_auc_score(attack, scores, max_fpr=max_fpr))


def run(seed: int = 0, n_rare: int = 4) -> dict:
    df = simulate(seed=seed)
    X, y, veh = windows(df)
    rng = np.random.default_rng(seed)
    # Découpage par véhicule, stratifié par type d'attaque du véhicule (tous les types dans le test).
    vtype = pd.Series(y).groupby(veh).agg(lambda s: next((a for a in s if a != "aucune"), "aucune"))
    test_v = np.concatenate([rng.choice(g.index, max(1, int(round(0.3 * len(g)))), replace=False)
                             for _, g in vtype.groupby(vtype)])
    te = np.isin(veh, test_v)
    tr = ~te
    benign_tr = X[tr & (y == "aucune")]
    is_att = (y != "aucune").astype(int)

    # Seuils calibrés à 1 % de faux positifs sur une partie du trafic honnête d'apprentissage.
    cut = int(0.8 * len(benign_tr))
    fit_b, cal_b = benign_tr[:cut], benign_tr[cut:]

    # 1. Non supervisé
    unsup, intervals, delays, tradeoff = {}, {}, {}, {}
    for name, det in [("Règles de plausibilité", RuleDetector()), ("Isolation Forest", IForestDetector()),
                      ("Autoencodeur", AutoencoderDetector()), ("GAN (critique)", GANDetector("gan")),
                      ("WGAN-GP (critique)", GANDetector("wgan-gp"))]:
        det.fit(fit_b)
        s = det.score(X[te])
        thr = threshold_at_fpr(det.score(cal_b))
        intervals[name] = recall_intervals(s, y[te], thr)
        tradeoff[name] = recall_at_fpr(det.score(cal_b), s, y[te])
        d = detection_delay(s, is_att[te], veh[te], thr)
        delays[name] = {"véhicules attaquants": len(d), "détectés": int(d.notna().sum()), "délai médian": d.median()}
        unsup[name] = {"AUC": roc_auc_score(is_att[te], s), **recall_by_attack(s, y[te], thr)}
    unsup = pd.DataFrame(unsup).T

    # 2. Peu d'attaques étiquetées : n_rare fenêtres par type, avec ou sans augmentation par cGAN.
    att_idx = {a: np.flatnonzero(tr & (y == a)) for a in ATTACKS}
    rare = np.concatenate([rng.choice(i, min(n_rare, len(i)), replace=False) for i in att_idx.values() if len(i)])
    Xr = np.concatenate([X[tr & (y == "aucune")], X[rare]])
    yr = np.concatenate([np.zeros((tr & (y == "aucune")).sum()), np.ones(len(rare))])
    cgan = ConditionalWGAN(len(ATTACKS)).fit(X[rare], np.array([ATTACKS.index(a) for a in y[rare]]))
    synth = np.concatenate([cgan.sample(k, 300) for k, a in enumerate(ATTACKS) if len(att_idx[a])])
    Xa, ya = np.concatenate([Xr, synth]), np.concatenate([yr, np.ones(len(synth))])
    full_idx = np.flatnonzero(tr)

    def sup_eval(model):
        s = model.score(X[te])
        thr = threshold_at_fpr(model.score(cal_b))
        return {"AUC": roc_auc_score(is_att[te], s), **recall_by_attack(s, y[te], thr)}

    aug = pd.DataFrame({
        f"{n_rare} attaques réelles / type": sup_eval(SupervisedDetector().fit(Xr, yr)),
        f"{n_rare} réelles + 300 générées (cGAN)": sup_eval(SupervisedDetector().fit(Xa, ya)),
        "Toutes les attaques étiquetées (référence)": sup_eval(SupervisedDetector().fit(X[full_idx], is_att[full_idx])),
    }).T

    # 3. Robustesse : évasion PGD contre le détecteur supervisé, puis entraînement adverse.
    eps = 0.5  # en espace log1p des incohérences : l'attaquant peut les réduire d'un facteur ~1,6
    att_te = te & (y != "aucune")
    rob = {}
    for name, model in [("Détecteur standard", SupervisedDetector().fit(X[full_idx], is_att[full_idx])),
                        ("Avec entraînement adverse", SupervisedDetector().fit(X[full_idx], is_att[full_idx],
                                                                               adversarial_eps=eps))]:
        thr = threshold_at_fpr(model.score(cal_b))
        clean = float((model.score(X[att_te]) > thr).mean())
        evaded = float((model.score(model.evade(X[att_te], eps)) > thr).mean())
        rob[name] = {"Rappel (attaques normales)": clean, f"Rappel (attaques évasives, ε={eps})": evaded}
    return {"non_supervise": unsup, "augmentation": aug, "robustesse": pd.DataFrame(rob).T,
            "intervalles": pd.concat(intervals), "delais": pd.DataFrame(delays).T, "compromis": pd.concat(tradeoff),
            "n_fenetres": len(X), "n_test": int(te.sum()), "data": (X, y, veh, te)}


def false_alarms_per_hour(scores, y, thr, window_s: float = 1.0, n_vehicles: int = 1) -> float:
    """Fausses alarmes par heure de conduite honnête, au seuil `thr`.

    Un taux de 1 % paraît faible, mais avec une fenêtre par seconde il donne 36 fausses
    alarmes par heure et par véhicule : c'est ce chiffre qu'un opérateur subit. On le
    calcule sur les fenêtres normales (`y == "aucune"`) de durée `window_s` secondes,
    multiplié par le nombre de véhicules suivis."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    if window_s <= 0 or n_vehicles < 1:
        raise ValueError("window_s doit être positif et n_vehicles au moins 1")
    benign = y == "aucune"
    if not benign.any():
        raise ValueError("il faut des fenêtres normales")
    rate = float((scores[benign] > thr).mean())
    return rate * 3600.0 / window_s * n_vehicles


def benign_tail_scores(benign_cal, scores) -> np.ndarray:
    """Convertit un score brut en part des fenêtres normales de calibration qui ont un score
    au moins aussi élevé (p-valeur empirique). 1 = banal, proche de 0 = jamais vu chez les
    véhicules honnêtes. Rend comparables des détecteurs dont les scores n'ont pas la même
    échelle (règles, erreur de reconstruction, critique de GAN)."""
    cal = np.sort(np.asarray(benign_cal, dtype=float))
    if cal.size == 0:
        raise ValueError("il faut des scores normaux de calibration")
    s = np.asarray(scores, dtype=float)
    above = cal.size - np.searchsorted(cal, s, side="left")
    return (above + 1) / (cal.size + 1)


def ensemble_scores(benign_cals, score_lists) -> np.ndarray:
    """Combine plusieurs détecteurs : chacun est ramené à sa p-valeur empirique sur les
    fenêtres normales (`benign_tail_scores`), puis on garde la plus petite, corrigée par le
    nombre de détecteurs (Bonferroni). Le résultat est un score d'anomalie (plus grand =
    plus suspect) : -log10 de la p-valeur combinée, plafonnée à 1. Un seuil de 2 correspond
    alors à un taux de fausses alarmes d'au plus environ 1 % sur les données de calibration."""
    if len(benign_cals) != len(score_lists) or not score_lists:
        raise ValueError("il faut autant de jeux de calibration que de détecteurs (au moins un)")
    p = np.vstack([benign_tail_scores(c, s) for c, s in zip(benign_cals, score_lists)])
    combined = np.minimum(1.0, p.min(axis=0) * len(score_lists))
    return -np.log10(combined)


def benign_drift(benign_ref, benign_new, fpr: float = 0.01, alpha: float = 0.01) -> dict:
    """Le trafic normal a-t-il changé depuis le réglage du seuil ?

    Le seuil est réglé sur `fpr` fausses alarmes avec les scores normaux de référence. Sur
    une nouvelle période (autre ville, mise à jour des capteurs, météo), on mesure :
    - le taux de fausses alarmes réellement obtenu avec l'ancien seuil ;
    - un test de Kolmogorov-Smirnov entre les deux distributions de scores normaux ;
    - le seuil qu'il faudrait pour revenir à `fpr`.
    `derive` vaut True si le test KS rejette l'égalité au niveau `alpha` ET que le taux de
    fausses alarmes a au moins doublé : on ne recalibre pas pour un écart sans conséquence."""
    from scipy.stats import ks_2samp

    ref = np.asarray(benign_ref, dtype=float)
    new = np.asarray(benign_new, dtype=float)
    if ref.size < 10 or new.size < 10:
        raise ValueError("il faut au moins 10 scores normaux dans chaque période")
    if not 0 < fpr < 1:
        raise ValueError("fpr doit être entre 0 et 1")
    thr = threshold_at_fpr(ref, fpr)
    observed = float((new > thr).mean())
    ks = ks_2samp(ref, new)
    return {"seuil": thr, "fausses_alarmes_attendues": fpr, "fausses_alarmes_observees": observed,
            "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "nouveau_seuil": threshold_at_fpr(new, fpr),
            "derive": bool(ks.pvalue < alpha and observed >= 2 * fpr)}


def mcnemar_detectors(caught_a, caught_b) -> dict:
    """Test exact de McNemar : deux détecteurs, réglés au même taux de faux positifs, ont-ils
    vraiment un rappel différent sur les mêmes fenêtres d'attaque ?

    Seules comptent les fenêtres où ils ne sont pas d'accord : `seul_a` (A détecte, B rate)
    et `seul_b`. Sous l'hypothèse d'égalité, chaque désaccord penche d'un côté avec une
    probabilité 1/2 : la p-valeur bilatérale vient de la loi binomiale. `complementarite`
    est la part des attaques vues par un seul des deux : un ensemble n'a d'intérêt que si
    elle est grande."""
    from scipy.stats import binomtest

    a, b = np.asarray(caught_a, bool), np.asarray(caught_b, bool)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("il faut deux vecteurs non vides de même taille")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return {"seul_a": only_a, "seul_b": only_b, "les_deux": int((a & b).sum()),
            "aucun": int((~a & ~b).sum()), "p_value": float(p), "complementarite": n / a.size,
            "rappel_union": float((a | b).mean())}


def fdr_alerts(benign_cal, scores, alpha: float = 0.05) -> dict:
    """Alertes avec contrôle du taux de fausses découvertes (procédure de Benjamini-Hochberg).

    Un seuil à FPR fixé garantit la part de fenêtres normales qui sonnent, pas la part de
    fausses alertes parmi celles qui sonnent : quand les attaques sont rares, la plupart des
    alertes peuvent être fausses. Ici chaque fenêtre reçoit une p-valeur conforme
    (1 + nombre de scores normaux de calibration au moins aussi élevés) / (n + 1), puis la
    procédure de Benjamini-Hochberg garde le plus grand k tel que la k-ième plus petite
    p-valeur soit au plus k·alpha/m. En moyenne, au plus `alpha` des alertes sont fausses
    (fenêtres normales échangeables avec la calibration). Renvoie le masque des alertes,
    leur nombre et la p-valeur limite retenue."""
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être dans ]0, 1[")
    cal = np.sort(np.asarray(benign_cal, dtype=float))
    s = np.asarray(scores, dtype=float)
    if cal.size == 0 or s.size == 0:
        raise ValueError("il faut des scores de calibration et des scores à tester")
    n, m = cal.size, s.size
    p = (1 + n - np.searchsorted(cal, s, side="left")) / (n + 1)
    order = np.argsort(p, kind="stable")
    ok = np.flatnonzero(p[order] <= alpha * np.arange(1, m + 1) / m)
    alerts = np.zeros(m, dtype=bool)
    if ok.size:
        alerts[order[: ok[-1] + 1]] = True
    return {"alertes": alerts, "n_alertes": int(alerts.sum()),
            "p_limite": float(p[order[ok[-1]]]) if ok.size else 0.0, "p_valeurs": p}
