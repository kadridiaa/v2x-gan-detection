# Détection de mauvais comportements V2X sur un site logistique : détecteurs, GAN et robustesse

Sur un site logistique automatisé, les véhicules (tracteurs, camions) diffusent 10 fois par seconde des messages V2X : position, vitesse, cap, accélération. Le serveur de gestion du site s'en sert pour envoyer ses consignes de manœuvre. Un véhicule compromis peut **mentir** : il peut déclarer une position figée ou décalée, une vitesse aléatoire, un faux freinage, ou rejouer la trajectoire d'un autre véhicule.

Ce projet construit un banc d'essai complet :
1. comparer des **détecteurs d'anomalies**, dont les critiques de **GAN** (approche VehiGAN) ;
2. utiliser un **GAN conditionnel** pour générer des attaques quand les exemples étiquetés sont rares ;
3. **évaluer la robustesse** du détecteur à une attaque d'évasion, puis la renforcer par **entraînement adverse**.

## Données

Les données sont simulées : 60 véhicules sur un site clos de 300 × 200 m, et 2 minutes de messages à 10 Hz par véhicule.
- Un tiers des véhicules sont attaquants, avec 6 types d'attaque inspirés du jeu VeReMi, qui démarrent en cours de trajet.
- Les messages déclarés sont bruités (GNSS ±0,3 m).
- **La perception de l'infrastructure** est simulée : sur ~70 % du site, des caméras ou lidars voient les véhicules réels (±0,5 m), sans leur identité, avec 10 % d'occultations.

**Descripteurs** (fenêtres de 1 s) :
- cohérence entre déplacement et vitesse, entre cap et direction, entre variation de vitesse et accélération déclarée ;
- saut de position ;
- dérive nette sur la fenêtre ;
- **écart entre la position déclarée et l'objet le plus proche perçu par l'infrastructure**.

## Résultats

Le découpage se fait **par véhicule**, stratifié par type d'attaque. Les seuils sont fixés pour 1 % de faux positifs sur le trafic honnête.

**1. Détecteurs non supervisés**, appris sur le trafic honnête uniquement :

| Détecteur | AUC | Position constante | Décalage | Position aléatoire | Vitesse aléatoire | Faux freinage | Rejeu |
|---|---|---|---|---|---|---|---|
| Règles de plausibilité | 0,78 | 77 % | 25 % | 100 % | 100 % | 51 % | 13 % |
| Isolation Forest | 0,93 | 2 % | 14 % | 100 % | 30 % | 75 % | 7 % |
| Autoencodeur | 0,82 | 0 % | 40 % | 100 % | 100 % | 12 % | 40 % |
| GAN (critique) | 0,52 | 0 % | 0 % | 73 % | 28 % | 0 % | 0 % |
| WGAN-GP (critique) | 0,60 | 3 % | 0 % | 99 % | 99 % | 1 % | 1 % |

`python -m v2x` affiche aussi l'effectif et l'intervalle à 95 % (Wilson) de chaque rappel : par exemple 51 % [44 ; 58] pour les règles sur le faux freinage (194 fenêtres). Les fenêtres d'un même véhicule se ressemblent, donc l'incertitude réelle est plus large.

**Délai de détection** : sur les 6 véhicules attaquants du test, les règles de plausibilité donnent l'alerte dès la première fenêtre (délai médian nul), alors que l'Isolation Forest, pourtant meilleure en AUC, attend 8 fenêtres, soit environ 4 secondes. Avec 6 véhicules, c'est un ordre de grandeur et non une mesure précise.

**Fausses alarmes ou attaques manquées** (`study.recall_at_fpr`) : accepter 5 % de faux positifs au lieu de 1 % fait passer le rappel de l'Isolation Forest de 40 % à 66 %, alors que celui des règles ne gagne que 5 points (61 % à 66 %). Le taux mesuré sur le test s'écarte un peu du taux visé (2,4 % pour l'Isolation Forest réglée à 5 %) : le seuil est à vérifier sur du trafic récent.

**Le critique d'un GAN seul est un mauvais détecteur.** Il apprend à séparer données réelles et générées, pas à estimer une densité : son score n'a pas de raison d'être monotone avec l'« anormalité ». C'est pour cela que VehiGAN utilise un *ensemble* de nombreux WGAN, et c'est une piste d'amélioration ici. Aucun détecteur ne couvre toutes les attaques : les règles et l'autoencodeur se complètent. Le test exact de McNemar (`study.mcnemar_detectors`, sur les 1 044 fenêtres d'attaque du test, chaque détecteur réglé à 1 % de faux positifs) le confirme : les règles détectent 61 % des fenêtres, l'autoencodeur 52 % et l'Isolation Forest 40 %, et chaque écart est significatif (p < 10⁻⁷). Les règles et l'autoencodeur ne sont pas d'accord sur 23 % des fenêtres (166 vues seulement par les règles, 77 seulement par l'autoencodeur) : ensemble, ils en couvrent 68 %.

**Quand les attaques sont rares, la plupart des alertes sont fausses.** Un seuil à 1 % de faux positifs fixe la part de fenêtres normales qui sonnent, pas la part de fausses alertes. Avec les règles de plausibilité, en ne gardant que 37 fenêtres d'attaque pour 3 716 normales (1 %, moyenne sur 300 tirages), 62 % des alertes sont fausses. `study.fdr_alerts` donne à chaque fenêtre une p-valeur conforme puis applique la procédure de Benjamini-Hochberg : à un objectif de 10 % de fausses découvertes, on tombe à 16,5 % de fausses alertes (au-dessus de l'objectif, car les fenêtres normales de test viennent d'autres véhicules que la calibration), mais le rappel passe de 61 % à 40 %. Avec 10 attaques seulement, la procédure ne lève plus aucune alerte : c'est le prix de la garantie, et c'est là qu'un seuil par véhicule ou un cumul dans le temps (CUSUM) devient utile.

**2. Peu d'attaques étiquetées** : 4 exemples réels par type, avec ou sans 300 exemples générés par un WGAN-GP conditionnel, pour un détecteur supervisé (réseau de neurones) :

| Données d'apprentissage | AUC | Position constante | Faux freinage |
|---|---|---|---|
| 4 attaques réelles par type | 0,74 | 80 % | 61 % |
| 4 réelles + 300 générées (cGAN) | 0,76 | 87 % | 64 % |
| Toutes les attaques étiquetées (référence) | 0,96 | 95 % | 78 % |

L'augmentation aide un peu, mais ne remplace pas de vraies données : un GAN qui n'a vu que 4 exemples ne peut pas inventer la diversité qu'il n'a pas vue.

**3. Robustesse** : attaque d'évasion PGD, où l'attaquant « lisse » ses incohérences pour passer sous le seuil, puis entraînement adverse :

| Détecteur | Rappel (attaques normales) | Rappel (attaques évasives) |
|---|---|---|
| Standard | 75 % | **31 %** |
| Avec entraînement adverse | 66 % | **52 %** |

L'évasion divise le rappel par plus de deux. L'entraînement adverse récupère une bonne part de la robustesse, au prix d'un rappel un peu plus faible sur les attaques normales : c'est le compromis classique robustesse/précision.

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install numpy pandas scipy scikit-learn pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu

set PYTHONPATH=src                # Linux/macOS : export PYTHONPATH=src
python -m v2x                     # ~1 min sur CPU
pytest -o pythonpath=src
```

## Architecture

```
src/v2x/
  simulate.py   Site, trajectoires, 6 attaques, perception de l'infrastructure
  features.py   Cohérence physique, écart à l'infrastructure, fenêtres de 1 s
  models.py     Règles, Isolation Forest, autoencodeur, GAN / WGAN-GP, cGAN, détecteur supervisé, PGD
  study.py      Les trois expériences, découpage par véhicule ; métriques d'alerte (seuil à FPR fixé et son intervalle bootstrap, délais, précision, fausses alarmes par heure de conduite, combinaison de détecteurs par p-valeurs empiriques, détection séquentielle CUSUM par véhicule pour les attaques discrètes mais persistantes, alertes à hystérésis pour qu'une attaque donne un seul épisode, surveillance de la dérive du trafic normal : test KS et fausses alarmes réelles avec l'ancien seuil, test de McNemar pour comparer deux détecteurs sur les mêmes attaques)
tests/          Cohérence de la simulation, formes, règles, cGAN, évasion
```

## Ce que j'ai appris

- **GAN en PyTorch** : perte BCE classique vs Wasserstein avec pénalité de gradient (WGAN-GP), plus stable. Version conditionnelle pour générer une classe donnée.
- **Pourquoi un discriminateur n'est pas un détecteur d'anomalies** : il sépare deux distributions, il n'estime pas une densité. D'où les ensembles (VehiGAN) ou les approches par reconstruction.
- **Attaques adverses** : PGD avec contrainte réaliste (l'attaquant ne peut que réduire ses incohérences), et entraînement adverse.
- **Sécurité V2X** : typologie des mauvais comportements (VeReMi), vérifications de plausibilité, et apport décisif d'une source indépendante (la perception de l'infrastructure) contre le rejeu et les positions falsifiées.
- **Évaluation honnête** : découpage par véhicule, seuils fixés à taux de faux positifs constant, et résultats négatifs rapportés tels quels.

## Pistes d'amélioration

- Ensemble de WGAN (comme VehiGAN), et détection par reconstruction (AnoGAN / BiGAN).
- Pistage multi-objets côté infrastructure (association de pistes), plutôt que la distance à l'objet le plus proche.
- Générer des attaques *adaptatives* avec un GAN qui optimise à la fois le réalisme et l'évasion du détecteur.
- Tester sur le jeu public VeReMi Extension.

Références : J. Zhang, I. Ben Jemaa, K. Pasini, *Towards an Open Source Benchmarking Framework to Secure V2X Perception in Intersections*, ITSC 2026 ; M. H. Shahriar et al., *VehiGAN*, ICDCS 2024.
