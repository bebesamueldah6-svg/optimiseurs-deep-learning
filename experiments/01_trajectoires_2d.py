"""Expérience 1 — Trajectoires des 9 optimiseurs sur 4 paysages 2D.

Produit, pour chaque paysage, une grille 3×3 (un panneau par algorithme)
et une figure qui compare l'écart au minimum J(θₜ) − J* au fil des itérations.
"""
import numpy as np
from _style import COLORS, DASH, NAMES, plt, save

from optim import ALL_OPTIMIZERS
from optim.surfaces import SURFACES, run

N_ITER, SEED = 300, 0


def main():
    fig_loss, axes_loss = plt.subplots(2, 2, figsize=(12, 8))
    summary = []
    for ax_loss, (key_s, S) in zip(axes_loss.flat, SURFACES.items()):
        X, Y, Z = S.J_grid(160)
        Jmin = S.J(S.minimum)
        levels = np.quantile(np.log10(Z - Z.min() + 1e-6), np.linspace(0, 1, 16))
        fig, axes = plt.subplots(3, 3, figsize=(12, 12 * (S.box[3] - S.box[2]) / (S.box[1] - S.box[0]) + 0.6),
                                 sharex=True, sharey=True)
        for ax, key in zip(axes.flat, ALL_OPTIMIZERS):
            path = run(S, key, n_iter=N_ITER, seed=SEED)
            gap = np.array([S.J(p) - Jmin for p in path])
            ax.contourf(X, Y, np.log10(Z - Z.min() + 1e-6), levels=levels, cmap="Blues_r", alpha=0.55)
            ax.contour(X, Y, np.log10(Z - Z.min() + 1e-6), levels=levels, colors="#5a6b85", linewidths=0.4, alpha=0.6)
            ax.plot(path[:, 0], path[:, 1], color=COLORS[key], lw=1.6, linestyle=DASH.get(key, "-"))
            ax.plot(*path[0], "o", mfc="white", mec="black", ms=6)
            ax.plot(*path[-1], "o", color=COLORS[key], mec="white", ms=7)
            ax.plot(*S.minimum, "x", color="black", ms=8, mew=2)
            diverged = len(path) <= N_ITER
            ax.set_title(NAMES[key] + ("  (diverge)" if diverged else f"   J−J* = {gap[-1]:.1e}"),
                         color=COLORS[key] if key != "batch" else "black")
            ax.set_xlim(S.box[:2]); ax.set_ylim(S.box[2:]); ax.grid(False)
            ax_loss.semilogy(np.maximum(gap, 1e-10), color=COLORS[key], label=NAMES[key],
                             linestyle=DASH.get(key, "-"), lw=1.4)
            summary.append((S.name, NAMES[key], gap[-1], diverged))
        fig.suptitle(f"{S.name} — trajectoires sur {N_ITER} itérations (○ départ, × minimum global)",
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        save(fig, f"trajectoires_{key_s}.png")
        ax_loss.set_title(S.name); ax_loss.set_xlabel("itération t"); ax_loss.set_ylabel("J(θₜ) − J*")
    handles, labels = axes_loss[0, 0].get_legend_handles_labels()
    fig_loss.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig_loss.suptitle("Écart au minimum au fil des itérations (échelle log)", fontweight="bold")
    fig_loss.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig_loss, "pertes_2d.png")

    print("\nRésumé (J − J* final) :")
    for s, n, g, d in summary:
        print(f"  {s:22s} {n:20s} {'DIVERGE' if d else f'{g:.2e}'}")


if __name__ == "__main__":
    main()
