# Optimiseurs du deep learning, codés à la main

Mini-projet pour **comprendre** les 9 algorithmes d'optimisation du cours
*Optimisation pour l'apprentissage profond* (L. Trottier) : chacun est réécrit
à partir des formules des diapositives, en **NumPy** puis en **PyTorch**,
testé, et mis à l'épreuve pour faire apparaître ce qu'il apporte et où il coince.

![Trajectoires sur le paysage à minima locaux](figures/trajectoires_local_minima.png)

## Ce que contient le projet

| Partie | Fichier | Ce qu'on y apprend |
|---|---|---|
| 9 optimiseurs NumPy | [`optim/numpy_optimizers.py`](optim/numpy_optimizers.py) | la règle de mise à jour de chaque algorithme, ligne par ligne |
| Optimiseurs PyTorch | [`optim/torch_optimizers.py`](optim/torch_optimizers.py) | comment écrire un vrai `torch.optim.Optimizer` (et pourquoi Nesterov exige une `closure`) |
| Paysages 2D | [`optim/surfaces.py`](optim/surfaces.py) | ravin, vallée de Rosenbrock, minima locaux, point selle |
| Notebook guidé | [`notebooks/comprendre_les_optimiseurs.ipynb`](notebooks/comprendre_les_optimiseurs.ipynb) | le cours pas à pas, avec une expérience par algorithme |
| 5 expériences | [`experiments/`](experiments/) | trajectoires, limites, sensibilité à ε, données réelles |
| Tests | [`tests/`](tests/) | 26 tests, dont l'égalité exacte avec `torch.optim` |
| Tableau de bord | [`docs/index.html`](docs/index.html) | comparaison interactive dans le navigateur |

## Les 9 algorithmes

| # | Algorithme | Règle de mise à jour | Diapos |
|---|---|---|---|
| 1 | Batch GD | θ ← θ − ε · ∇J(θ) sur les N exemples | 12–14 |
| 2 | SGD | θ ← θ − ε · ĝ, ĝ estimé sur un mini-batch de m exemples | 15–20 |
| 3 | SGD + Momentum | v ← αv − εĝ ; θ ← θ + v | 21–24 |
| 4 | SGD + Nesterov | θ̄ ← θ + αv ; v ← αv − ε∇J(θ̄) ; θ ← θ + v | 25–27 |
| 5 | Adagrad | r ← r + ĝ⊙ĝ ; θ ← θ − ε/(δ+√r) ⊙ ĝ | 28–31 |
| 6 | RMSprop | r ← ρr + (1−ρ)ĝ⊙ĝ ; θ ← θ − ε/(δ+√r) ⊙ ĝ | 32–34 |
| 7 | RMSprop + Momentum | r comme RMSprop ; v ← αv − ε/(δ+√r) ⊙ ĝ ; θ ← θ + v | 35–36 |
| 8 | RMSprop + Nesterov | idem, avec le gradient pris en θ̄ = θ + αv | 37–38 |
| 9 | Adam | s, r moyennes mobiles ; ŝ = s/(1−ρ₁ᵗ), r̂ = r/(1−ρ₂ᵗ) ; θ ← θ − ε ŝ/(√r̂+δ) | 40–42 |

Utilisation :

```python
import numpy as np
from optim import Adam

opt = Adam(lr=0.01)
theta = np.array([3.0, -2.0])
for t in range(1000):
    theta = opt.step(theta, grad_fn)   # grad_fn(θ) renvoie le gradient (exact ou de mini-batch)
```

## Les limites, démontrées

![Limites de chaque algorithme](figures/limites.png)

| Algorithme | Limite principale | Où la voir |
|---|---|---|
| Batch GD | piégé par le premier minimum local ; une seule MAJ pour N exemples | figure (a), `trajectoires_local_minima.png` |
| SGD | la perte fluctue ; très sensible à ε | figure (b), `sensibilite_lr.png` |
| Momentum | dépasse le minimum ; un hyperparamètre α en plus | figure (c) |
| Nesterov | dépasse moins, mais reste sensible à ε et α | figure (c) |
| Adagrad | le pas effectif ε/(δ+√r) tend vers 0 | figure (d), `pertes_2d.png` |
| RMSprop | second moment biaisé au démarrage, premiers pas trop grands | figure (e) |
| RMSprop + Momentum / Nesterov | biais hérité ; pas de justification théorique claire | `trajectoires_*.png` |
| Adam *(hors cours)* | mémoire ×3 ; plafonne dans le bruit si ε reste constant | figure (f) |

![Carte des limites](figures/carte_limites.png)

Les scores de la carte (0 à 3) sont une synthèse personnelle des diapositives, pas des valeurs du cours.

## Résultats

### Sensibilité au taux d'apprentissage

Balayage de ε sur 4 ordres de grandeur (ravin, gradient bruité, médiane de 5 tirages).
La dernière colonne mesure la largeur de la plage de ε qui donne J < 10⁻² :
plus elle est large, plus l'algorithme est facile à régler.

![Sensibilité à ε](figures/sensibilite_lr.png)

| Algorithme | Meilleur ε | J minimal | Plage utile (décades) |
|---|---|---|---|
| RMSprop + Momentum | 0.00316 | 3.3e-03 | 1.38 |
| RMSprop + Nesterov | 0.00422 | 3.2e-03 | 1.38 |
| Adagrad | 0.422 | 5.6e-04 | 1.00 |
| Adam | 0.0562 | 2.2e-03 | 1.00 |
| RMSprop | 0.0316 | 1.8e-03 | 0.50 |
| SGD + Momentum | 0.0178 | 2.5e-03 | 0.50 |
| SGD + Nesterov | 0.0178 | 2.4e-03 | 0.50 |
| SGD | 0.178 | 2.8e-03 | 0.25 |

SGD a la plage la plus étroite : c'est la limite « ε a une grande influence » de la diapo 20.

### Régression logistique NumPy sur données réelles

Jeu *Breast Cancer Wisconsin* (569 tumeurs, 30 variables), normalisation z-score,
mini-batchs m = 32, ε choisi par **recherche en grille** sur la perte de validation (diapos 64–65).

![Régression logistique](figures/regression_logistique.png)

| Algorithme | ε retenu | Perte validation | Exactitude test | MAJ effectuées |
|---|---|---|---|---|
| Batch GD | 1 | 0.0617 | 0.974 | 40 |
| SGD | 1 | 0.0448 | 0.974 | 440 |
| SGD + Momentum | 0.1 | 0.0458 | 0.974 | 440 |
| SGD + Nesterov | 0.1 | 0.0454 | 0.974 | 440 |
| Adagrad | 0.3 | 0.0422 | 0.965 | 440 |
| RMSprop | 0.01 | 0.0412 | 0.965 | 440 |
| RMSprop + Momentum | 0.001 | 0.0414 | 0.965 | 440 |
| RMSprop + Nesterov | 0.001 | 0.0413 | 0.965 | 440 |
| Adam | 0.03 | 0.0427 | 0.974 | 440 |

Pour un même nombre d'époques, Batch GD ne fait que 40 mises à jour contre 440 et finit avec la perte la plus haute.
Sur ce problème convexe et facile, tous les autres atteignent 96–97 % en test : les écarts se jouent surtout sur la vitesse et la facilité de réglage.

### PyTorch : version maison contre `torch.optim`

Réseau « structure de base » du cours (Linéaire sans biais, init. Kaiming → BatchNorm → ReLU, ×2)
sur les chiffres manuscrits 8×8 de scikit-learn, même initialisation et même ordre des mini-batchs.

![Maison vs torch.optim](figures/pytorch_maison_vs_officiel.png)

| Algorithme | ε | Test (maison) | Test (torch.optim) |
|---|---|---|---|
| SGD | 0.1 | 0.975 | 0.975 |
| SGD + Momentum | 0.03 | 0.981 | 0.981 |
| SGD + Nesterov | 0.03 | 0.978 | 0.978 |
| Adagrad | 0.05 | 0.978 | 0.978 |
| RMSprop | 0.001 | 0.981 | 0.981 |
| RMSprop + Momentum | 0.0003 | 0.978 | 0.981 |
| RMSprop + Nesterov | 0.0003 | 0.981 | — (absent de torch.optim) |
| Adam | 0.001 | 0.978 | 0.978 |

Les courbes se superposent. Les tests (`tests/test_torch_optimizers.py`) vérifient l'égalité des poids
à 10⁻⁵ près sur 60 pas ; le petit écart de RMSprop + Momentum après 25 époques vient de l'accumulation
des arrondis en virgule flottante.

## Tableau de bord interactif

[`docs/index.html`](docs/index.html) fait tourner les 9 algorithmes dans le navigateur : choix du paysage,
du taux ε, du bruit du mini-batch, du point de départ, légende de convergence et carte des limites.
Ouvrez le fichier directement, ou activez **GitHub Pages** (Settings → Pages → branche `main`, dossier `/docs`).

## Installation

```bash
git clone https://github.com/<votre-nom-utilisateur>/optimiseurs-deep-learning.git
cd optimiseurs-deep-learning
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                    # 26 tests
python run_all.py            # régénère figures/ et results/ (≈ 1 min)
jupyter notebook notebooks/comprendre_les_optimiseurs.ipynb
```

## Structure

```
optimiseurs-deep-learning/
├── optim/
│   ├── numpy_optimizers.py      # les 9 algorithmes en NumPy
│   ├── torch_optimizers.py      # versions torch.optim.Optimizer
│   └── surfaces.py              # paysages 2D + fonction run()
├── experiments/
│   ├── 01_trajectoires_2d.py
│   ├── 02_limites.py
│   ├── 03_sensibilite_lr.py
│   ├── 04_regression_logistique.py
│   └── 05_reseau_pytorch.py
├── notebooks/comprendre_les_optimiseurs.ipynb
├── tests/
├── figures/  results/           # sorties générées
├── docs/index.html              # tableau de bord interactif
└── run_all.py
```

## Ce que j'en retiens

- Tous ces algorithmes partagent la même boucle ; ils ne diffèrent que par le calcul de la direction **d**.
- Le **bruit** de SGD n'est pas qu'un défaut : il aide parfois à sortir d'un minimum local.
- Le **momentum** accélère dans les ravins mais dépasse le minimum ; Nesterov corrige en regardant « en avance ».
- Les méthodes **adaptatives** rendent ε plus facile à régler, au prix de mémoire et de biais qu'Adam corrige.
- Aucun ne dispense d'un **horaire de taux d'apprentissage** ni d'une recherche d'hyperparamètres.

## Crédits

- Cours : *Optimisation pour l'apprentissage profond*, Ludovic Trottier.
- Données : Breast Cancer Wisconsin et Digits, via scikit-learn.
- Auteur : **Dah Bébé Samuel** — Master 1 Data Science, Big Data et IA, INP-HB Yamoussoukro.

Licence MIT.
