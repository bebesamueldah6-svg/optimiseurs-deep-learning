"""Expérience 4 — Les 9 optimiseurs NumPy sur un vrai jeu de données.

Tâche : régression logistique sur le jeu « Breast Cancer Wisconsin »
(569 tumeurs, 30 variables, bénin / malin), fourni par scikit-learn.

Étapes reprises du cours :
  - normalisation z-score calculée sur l'entraînement seulement (diapo 81)
  - mini-batchs de taille m = 32 ; Batch GD utilise les N exemples (diapos 12-15)
  - choix de ε par recherche en grille sur une échelle log (diapos 64-65),
    selon la perte de validation
"""
import numpy as np
from _style import COLORS, DASH, NAMES, RES, plt, save
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from optim import ALL_OPTIMIZERS, make

EPOCHS, M, SEED = 40, 32, 0
GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def load():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.25, random_state=SEED, stratify=ytr)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8                  # z-score sur l'entraînement
    norm = lambda A: np.c_[(A - mu) / sd, np.ones(len(A))]   # + colonne de biais
    return norm(Xtr), ytr, norm(Xva), yva, norm(Xte), yte


sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def loss(w, X, y):
    p = sigmoid(X @ w)
    return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))


def grad(w, X, y):
    return X.T @ (sigmoid(X @ w) - y) / len(y)


def accuracy(w, X, y):
    return np.mean((X @ w > 0) == y)


def train(key, lr, Xtr, ytr, Xva, yva):
    rng = np.random.default_rng(SEED)
    opt, w = make(key, lr=lr), np.zeros(Xtr.shape[1])
    hist = {"train": [loss(w, Xtr, ytr)], "val": [loss(w, Xva, yva)], "acc": [accuracy(w, Xva, yva)], "updates": 0}
    for _ in range(EPOCHS):
        if key == "batch":                                       # une seule MAJ par époque
            batches = [np.arange(len(ytr))]
        else:
            perm = rng.permutation(len(ytr))
            batches = [perm[i:i + M] for i in range(0, len(perm), M)]
        for idx in batches:
            Xb, yb = Xtr[idx], ytr[idx]
            w = opt.step(w, lambda th: grad(th, Xb, yb))
            hist["updates"] += 1
        hist["train"].append(loss(w, Xtr, ytr))
        hist["val"].append(loss(w, Xva, yva))
        hist["acc"].append(accuracy(w, Xva, yva))
    return w, hist


def main():
    Xtr, ytr, Xva, yva, Xte, yte = load()
    print(f"Entraînement {len(ytr)} · validation {len(yva)} · test {len(yte)} · {Xtr.shape[1] - 1} variables")
    best = {}
    for key in ALL_OPTIMIZERS:
        scores = []
        for lr in GRID:
            w, h = train(key, lr, Xtr, ytr, Xva, yva)
            v = h["val"][-1]
            scores.append((v if np.isfinite(v) else np.inf, lr, w, h))
        v, lr, w, h = min(scores, key=lambda s: s[0])
        best[key] = dict(lr=lr, w=w, h=h, grid=[(s[1], s[0]) for s in scores])

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for key, b in best.items():
        kw = dict(color=COLORS[key], ls=DASH.get(key, "-"), label=f"{NAMES[key]} (ε = {b['lr']:g})")
        axes[0].plot(b["h"]["train"], **kw)
        axes[1].plot(b["h"]["acc"], **kw)
        axes[2].semilogx([g[0] for g in b["grid"]], [min(g[1], 1.0) for g in b["grid"]], marker="o",
                         color=COLORS[key], ls=DASH.get(key, "-"), ms=4)
    axes[0].set(title="Perte d'entraînement (même nombre d'époques)", xlabel="époque", ylabel="entropie croisée",
                yscale="log")
    axes[1].set(title="Exactitude en validation", xlabel="époque", ylabel="exactitude", ylim=(0.85, 1.0))
    axes[2].set(title="Recherche en grille de ε (perte de validation)", xlabel="ε (échelle log)",
                ylabel="perte de validation après 40 époques")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Régression logistique NumPy — Breast Cancer Wisconsin, m = 32", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "regression_logistique.png")

    lines = ["| Algorithme | ε retenu | Perte validation | Exactitude test | MAJ effectuées |", "|---|---|---|---|---|"]
    for key, b in best.items():
        lines.append(f"| {NAMES[key]} | {b['lr']:g} | {b['h']['val'][-1]:.4f} | "
                     f"{accuracy(b['w'], Xte, yte):.3f} | {b['h']['updates']} |")
    (RES / "regression_logistique.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
