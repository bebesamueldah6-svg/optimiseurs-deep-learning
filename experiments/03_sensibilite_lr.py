"""Expérience 3 — Sensibilité au taux d'apprentissage ε (diapos 20 et 50).

Pour chaque algorithme, on balaie ε sur 3 ordres de grandeur sur le ravin
(gradient bruité σ = 0.5, médiane de 5 tirages, 150 itérations) et on mesure J final. Une courbe large et
plate = algorithme robuste ; une « vallée » étroite = ε difficile à régler.
"""
import numpy as np
from _style import COLORS, DASH, NAMES, RES, plt, save

from optim import ALL_OPTIMIZERS, make
from optim.surfaces import SURFACES

S = SURFACES["ravine"]
LRS = np.logspace(-3, 1, 33)
CAP = 1e3          # au-delà : divergence


def final_loss(key, lr, n=150, seeds=5):
    """Médiane sur 5 tirages du J final, avec un gradient légèrement bruité (σ = 0.5)."""
    out = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        opt, th = make(key, lr=lr), S.start.copy()
        grad_fn = S.stochastic_grad(rng, sigma=0.5)
        for _ in range(n):
            th = opt.step(th, grad_fn)
            if not np.all(np.isfinite(th)) or np.abs(th).max() > 1e4:
                break
        out.append(CAP if not np.all(np.isfinite(th)) or np.abs(th).max() > 1e4 else min(S.J(th), CAP))
    return float(np.median(out))


def main():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    rows = []
    for key in ALL_OPTIMIZERS:
        if key == "batch":
            continue   # identique à SGD sans bruit
        J = np.array([final_loss(key, lr) for lr in LRS])
        ax.loglog(LRS, np.maximum(J, 1e-12), color=COLORS[key], label=NAMES[key], ls=DASH.get(key, "-"))
        good = LRS[J < 1e-2]
        width = np.log10(good.max() / good.min()) if len(good) else 0
        rows.append((NAMES[key], LRS[np.argmin(J)], J.min(), width))
    ax.axhline(1e-2, color="#8a909c", ls=":", lw=1)
    ax.text(LRS[0], 1.5e-2, "seuil « bonne solution » J < 10⁻²", fontsize=8, color="#5a606c")
    ax.axhspan(CAP * 0.5, CAP * 2, color="#fbe2e2", zorder=0)
    ax.text(LRS[-1], CAP * 0.6, "divergence (NaN / Inf)", ha="right", va="top", fontsize=8, color="#b42323")
    ax.set(xlabel="taux d'apprentissage ε", ylabel="J(θ) après 150 itérations",
           title="Sensibilité à ε sur le ravin allongé (gradient bruité, médiane de 5 tirages)")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    save(fig, "sensibilite_lr.png")

    lines = ["| Algorithme | Meilleur ε | J minimal | Largeur de la plage utile (décades) |", "|---|---|---|---|"]
    for n, lr, j, w in sorted(rows, key=lambda r: -r[3]):
        lines.append(f"| {n} | {lr:.3g} | {'< 1e-12' if j < 1e-12 else f'{j:.1e}'} | {w:.2f} |")
    (RES / "sensibilite_lr.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
