"""`python -m v2x` : lance l'étude complète et affiche les tableaux de résultats."""

import warnings

import pandas as pd

from .study import run

warnings.filterwarnings("ignore")
r = run()
with pd.option_context("display.width", 250, "display.max_columns", 12):
    print(f"{r['n_fenetres']} fenêtres de 1 s, dont {r['n_test']} en test\n")
    print("1. Détecteurs non supervisés (AUC et rappel par attaque à 1 % de faux positifs)\n",
          r["non_supervise"].round(2), "\n")
    print("   Rappel par attaque avec intervalle à 95 % (Wilson)\n", r["intervalles"].round(2), "\n")
    print("   Délai de détection (en fenêtres de 1 s, pas de 0,5 s)\n", r["delais"], "\n")
    print("   Rappel selon le taux de faux positifs accepté\n", r["compromis"].round(3), "\n")
    print("2. Peu d'attaques étiquetées : augmentation par GAN conditionnel\n", r["augmentation"].round(2), "\n")
    print("3. Robustesse à l'évasion (PGD) et entraînement adverse\n", r["robustesse"].round(2))
