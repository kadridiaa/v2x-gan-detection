"""Fenêtres de messages et descripteurs de cohérence physique.

Un message honnête est cohérent avec le précédent : le déplacement observé correspond à
vitesse x dt dans la direction du cap, et la variation de vitesse à l'accélération déclarée.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

from .simulate import DT, infrastructure_perception

WINDOW = 10  # messages (1 s)
COLS = ["err_deplacement", "err_cap", "err_acceleration", "saut_position", "vitesse", "ecart_infra",
        "zone_couverte"]
WINDOW_COLS = ["derive_fenetre"]


def consistency(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("vehicule")
    dx, dy = g.x.diff(), g.y.diff()
    dist = np.hypot(dx, dy)
    prev_v = g.vitesse.shift()
    out = pd.DataFrame({
        "vehicule": df.vehicule, "t": df.t, "attaque": df.attaque,
        "err_deplacement": (dist - prev_v * DT).abs(),
        # Cap déclaré vs direction du déplacement (uniquement si le véhicule bouge vraiment).
        "err_cap": np.where(dist > 0.2, np.abs(np.angle(np.exp(1j * (np.arctan2(dy, dx) - g.cap.shift())))), 0.0),
        "err_acceleration": ((df.vitesse - prev_v) / DT - g.acceleration.shift()).abs(),
        "saut_position": dist,
        "vitesse": df.vitesse,
    })
    out["ecart_infra"], out["zone_couverte"] = infra_gap(df)
    return out.dropna()


def infra_gap(df: pd.DataFrame, max_gap: float = 30.0):
    """Distance entre la position déclarée et l'objet perçu le plus proche par l'infrastructure,
    quand la position déclarée est dans une zone couverte (sinon 0 et zone_couverte = 0)."""
    seen, zones = infrastructure_perception(df)
    gap = np.zeros(len(df))
    inzone = np.zeros(len(df), bool)
    for x0, y0, x1, y1 in zones:
        inzone |= df.x.between(x0, x1).to_numpy() & df.y.between(y0, y1).to_numpy()
    tkey = df.t.round(1).to_numpy()
    for t, g in seen.groupby("t"):
        idx = np.flatnonzero((tkey == t) & inzone)
        if len(idx):
            d, _ = cKDTree(g[["x", "y"]].to_numpy()).query(df[["x", "y"]].to_numpy()[idx])
            gap[idx] = np.minimum(d, max_gap)
    no_obs = inzone & ~np.isin(tkey, seen.t.unique())
    gap[no_obs] = 0
    return gap, inzone.astype(float)


def windows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fenêtres glissantes (pas de 5 messages) : X (n, WINDOW, n_features), étiquette, véhicule."""
    c = consistency(df)
    X, y, veh = [], [], []
    pos = df.loc[c.index, ["x", "y"]].to_numpy()
    for v, g in c.groupby("vehicule"):
        a = np.log1p(g[COLS].to_numpy())  # échelles très différentes : compression logarithmique
        p = pos[c.vehicule.to_numpy() == v]
        speed = g.vitesse.to_numpy()
        lab = g.attaque.to_numpy()
        for s in range(0, len(g) - WINDOW, 5):
            # Dérive sur la fenêtre : déplacement net vs vitesse moyenne déclarée (robuste au bruit GNSS).
            drift = abs(np.hypot(*(p[s + WINDOW - 1] - p[s])) - speed[s:s + WINDOW - 1].mean() * (WINDOW - 1) * DT)
            # Écart moyen à l'infrastructure sur la fenêtre : un faux véhicule peut croiser par hasard
            # un objet réel, mais pas rester collé à lui pendant 1 s.
            gap = np.log1p(g.ecart_infra.to_numpy()[s:s + WINDOW].mean())
            X.append(np.hstack([a[s:s + WINDOW], np.full((WINDOW, 1), np.log1p(drift)), np.full((WINDOW, 1), gap)]))
            w = lab[s:s + WINDOW]
            y.append(w[-1] if (w != "aucune").mean() > 0.5 else "aucune")
            veh.append(v)
    return np.array(X, dtype=np.float32), np.array(y), np.array(veh)
