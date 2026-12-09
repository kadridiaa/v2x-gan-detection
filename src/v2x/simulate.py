"""Site logistique simulé : véhicules qui émettent des messages V2X (type CAM/BSM) à 10 Hz,
dont certains sont falsifiés par un attaquant.

Chaque message contient la position (x, y), la vitesse, le cap et l'accélération déclarés.
Les attaques reprennent la typologie du jeu VeReMi : position constante, décalage constant,
position aléatoire, vitesse aléatoire, arrêt progressif simulé, rejeu de messages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DT = 0.1  # s
ATTACKS = ["position_constante", "decalage_constant", "position_aleatoire", "vitesse_aleatoire",
           "arret_progressif", "rejeu"]


def _trajectory(n: int, rng) -> np.ndarray:
    """Trajet d'un tracteur ou d'un camion : allées rectilignes, virages, arrêts aux quais."""
    speed, heading = rng.uniform(2, 6), rng.uniform(0, 2 * np.pi)
    x, y = rng.uniform(0, 300), rng.uniform(0, 200)
    out = np.zeros((n, 5))
    stop = 0
    for i in range(n):
        if stop > 0:
            target = 0.0
            stop -= 1
        else:
            target = 5.0 if rng.random() > 0.002 else 0.0
            if target == 0:
                stop = rng.integers(30, 120)  # arrêt au quai de 3 à 12 s
        acc = np.clip((target - speed) * 0.4 + rng.normal(0, 0.15), -2.5, 1.5)
        speed = max(speed + acc * DT, 0.0)
        heading += rng.normal(0, 0.01) + (0.15 * DT if rng.random() < 0.02 else 0) * (speed > 0.5)
        x += speed * np.cos(heading) * DT
        y += speed * np.sin(heading) * DT
        # Le site est clos (300 x 200 m) : demi-tour aux limites.
        if not 0 <= x <= 300:
            heading, x = np.pi - heading, float(np.clip(x, 0, 300))
        if not 0 <= y <= 200:
            heading, y = -heading, float(np.clip(y, 0, 200))
        out[i] = [x, y, speed, heading, acc]
    return out


def simulate(n_vehicles: int = 60, n_msg: int = 1200, attacker_share: float = 0.3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    trajs = [_trajectory(n_msg, rng) for _ in range(n_vehicles)]
    for v, traj in enumerate(trajs):
        # Attaquants répartis équitablement entre les types d'attaque.
        attack = ATTACKS[v % len(ATTACKS)] if rng.random() < attacker_share else "aucune"
        declared = traj.copy()
        start = rng.integers(100, n_msg - 200)  # l'attaque commence en cours de trajet
        sl = slice(start, n_msg)
        if attack == "position_constante":
            declared[sl, :2] = declared[start, :2]
        elif attack == "decalage_constant":
            declared[sl, :2] += rng.uniform(15, 40, 2) * rng.choice([-1, 1], 2)
        elif attack == "position_aleatoire":
            declared[sl, 0] = rng.uniform(0, 300, n_msg - start)
            declared[sl, 1] = rng.uniform(0, 200, n_msg - start)
        elif attack == "vitesse_aleatoire":
            declared[sl, 2] = rng.uniform(0, 15, n_msg - start)
        elif attack == "arret_progressif":
            # Déclare un freinage jusqu'à l'arrêt alors que le véhicule continue.
            k = np.arange(n_msg - start)
            declared[sl, 2] = np.maximum(declared[start, 2] - 0.5 * k * DT, 0)
            declared[sl, 4] = np.where(declared[sl, 2] > 0, -0.5, 0)
        elif attack == "rejeu":
            other = trajs[(v + 1) % n_vehicles]
            declared[sl] = other[:n_msg - start]
        for i in range(n_msg):
            rows.append((v, i * DT, *declared[i], traj[i, 0], traj[i, 1],
                         attack if (attack != "aucune" and i >= start) else "aucune"))
    df = pd.DataFrame(rows, columns=["vehicule", "t", "x", "y", "vitesse", "cap", "acceleration", "x_reel", "y_reel",
                                     "attaque"])
    # Bruit de mesure GNSS/odométrie sur les messages déclarés.
    df["x"] += rng.normal(0, 0.3, len(df))
    df["y"] += rng.normal(0, 0.3, len(df))
    df["vitesse"] = np.maximum(df.vitesse + rng.normal(0, 0.1, len(df)), 0)
    return df


def infrastructure_perception(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Objets vus par les capteurs du site (caméras / lidars sur les zones couvertes) : positions
    réelles bruitées, sans identité. C'est la vérité « physique » à laquelle confronter les messages."""
    rng = np.random.default_rng(seed + 1)
    zones = [(0, 0, 180, 120), (120, 80, 300, 200)]  # zones couvertes (x0, y0, x1, y1) : ~70 % du site
    covered = np.zeros(len(df), bool)
    for x0, y0, x1, y1 in zones:
        covered |= df.x_reel.between(x0, x1).to_numpy() & df.y_reel.between(y0, y1).to_numpy()
    seen = df[covered & (rng.random(len(df)) < 0.9)]  # 10 % d'occultations
    return pd.DataFrame({"t": seen.t.round(1), "x": seen.x_reel + rng.normal(0, 0.5, len(seen)),
                         "y": seen.y_reel + rng.normal(0, 0.5, len(seen))}), zones
