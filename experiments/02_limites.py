"""Expérience 2 — Chaque limite du cours, démontrée par une petite simulation.

(a) Batch GD piégé dans un minimum local ; le bruit de SGD aide parfois à en sortir
(b) SGD : la variance du gradient fait fluctuer la perte ; m plus grand la réduit
(c) Momentum dépasse le minimum ; Nesterov freine plus tôt
(d) Adagrad : le pas effectif ε/(δ+√r) s'éteint, pas celui de RMSprop
(e) RMSprop : r part de 0, estimation biaisée au début ; Adam corrige
(f) Adam (hors cours) : avec ε constant, la perte plafonne dans le bruit
+ une carte de synthèse des limites (algorithme × critère).
"""
import numpy as np
from _style import COLORS, NAMES, plt, save

from optim import Adagrad, Adam, BatchGD, Momentum, Nesterov, RMSprop, SGD
from optim.surfaces import SURFACES

# fonction 1D à deux puits : minimum local vers −1.43, global vers +1.93
f = lambda t: 0.1 * t**2 - 1.2 * np.exp(-((t - 2) ** 2) / 0.5) - 0.6 * np.exp(-((t + 1.5) ** 2) / 0.3)
fp = lambda t: (0.2 * t + 1.2 * np.exp(-((t - 2) ** 2) / 0.5) * 2 * (t - 2) / 0.5
                + 0.6 * np.exp(-((t + 1.5) ** 2) / 0.3) * 2 * (t + 1.5) / 0.3)


def sgd_decay(theta0, rng, n=150, lr0=0.15, noise=3.0):
    """SGD avec ε_t = ε₀/(1+0.03t) (horaire de la diapo 59) sur la fonction 1D."""
    th, path = np.array([theta0]), [theta0]
    for t in range(n):
        opt = SGD(lr=lr0 / (1 + 0.03 * t))
        th = opt.step(th, lambda x: fp(x) + noise * rng.standard_normal(1))
        path.append(th[0])
    return np.array(path)


def panel_local_minima(ax):
    th, batch = np.array([-3.0]), [-3.0]
    opt = BatchGD(lr=0.15)
    for _ in range(150):
        th = opt.step(th, fp)
        batch.append(th[0])
    ax.plot(batch, color=COLORS["batch"], ls=(0, (5, 3)), label="Batch GD (gradient exact)")
    ax.plot(sgd_decay(-3.0, np.random.default_rng(1)), color=COLORS["sgd"], lw=1.1, alpha=0.5, label="SGD, tirage qui reste piégé")
    ax.plot(sgd_decay(-3.0, np.random.default_rng(5)), color=COLORS["sgd"], lw=1.4, label="SGD, tirage qui s'échappe")
    escapes = sum(sgd_decay(-3.0, np.random.default_rng(s))[-1] > 1 for s in range(200))
    for y, lab in [(1.93, "min global"), (-1.43, "min local")]:
        ax.axhline(y, color="#8a909c", ls=":", lw=1)
        ax.text(150, y + 0.12, lab, ha="right", fontsize=8, color="#5a606c")
    ax.set(title="(a) Batch GD : piégé dans un minimum local", xlabel="itération", ylabel="θ")
    ax.text(0.98, 0.04, f"SGD s'échappe dans {escapes}/200 tirages · Batch GD : jamais",
            transform=ax.transAxes, fontsize=8.5, color="#2b303a", ha="right")
    ax.set_ylim(-4.2, 3.2)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))


def panel_variance(ax):
    S = SURFACES["ravine"]
    for m, lw in [(8, 1.0), (32, 1.2), (128, 1.4)]:
        rng = np.random.default_rng(1)
        sigma = np.sqrt(32 / m)                     # écart-type ∝ 1/√m
        opt, th, J = SGD(lr=0.2), S.start.copy(), []
        for _ in range(200):
            th = opt.step(th, S.stochastic_grad(rng, sigma))
            J.append(S.J(th))
        ax.semilogy(J, lw=lw, color=COLORS["sgd"], alpha={8: 0.35, 32: 0.65, 128: 1}[m], label=f"SGD, m = {m}")
    opt, th, J = BatchGD(lr=0.2), S.start.copy(), []
    for _ in range(200):
        th = opt.step(th, S.grad)
        J.append(S.J(th))
    ax.semilogy(J, color=COLORS["batch"], ls=(0, (5, 3)), label="Batch GD")
    ax.set(title="(b) SGD : la variance fait fluctuer J", xlabel="itération", ylabel="J(θ)")
    ax.legend(fontsize=8)


def panel_overshoot(ax):
    grad = lambda x: x                               # J(θ) = θ²/2, minimum en 0
    for key, opt in [("sgd", SGD(0.1)), ("momentum", Momentum(0.1, 0.9)), ("nesterov", Nesterov(0.1, 0.9))]:
        th, path = np.array([3.0]), [3.0]
        for _ in range(60):
            th = opt.step(th, grad)
            path.append(th[0])
        ax.plot(path, color=COLORS[key], label=NAMES[key])
    ax.axhline(0, color="#8a909c", ls=":", lw=1)
    ax.set(title="(c) Momentum : dépasse le minimum θ* = 0", xlabel="itération", ylabel="θ")
    ax.legend(fontsize=8)


def panel_adagrad(ax):
    rng = np.random.default_rng(5)
    ada, rms = Adagrad(lr=1.0), RMSprop(lr=1.0, rho=0.99)
    th1 = th2 = np.zeros(1)
    e1, e2 = [], []
    for _ in range(500):
        g = 1 + 0.3 * rng.standard_normal(1)
        th1 = ada.step(th1, lambda _: g)
        th2 = rms.step(th2, lambda _: g)
        e1.append(ada.effective_lr()[0]); e2.append(rms.effective_lr()[0])
    ax.semilogy(e1, color=COLORS["adagrad"], label="Adagrad : r ← r + ĝ²")
    ax.semilogy(e2, color=COLORS["rmsprop"], label="RMSprop : r ← ρr + (1−ρ)ĝ²")
    ax.set(title="(d) Adagrad : le pas effectif ε/(δ+√r) → 0", xlabel="itération", ylabel="pas effectif / ε")
    ax.legend(fontsize=8)


def panel_bias(ax):
    rng = np.random.default_rng(9)
    r, raw, cor = 0.0, [], []
    for t in range(1, 301):
        g = 1 + 0.2 * rng.standard_normal()
        r = 0.99 * r + 0.01 * g * g
        raw.append(r); cor.append(r / (1 - 0.99**t))
    ax.plot(raw, color=COLORS["rmsprop"], label="r brut (RMSprop)")
    ax.plot(cor, color=COLORS["adam"], label="r̂ = r/(1−ρᵗ) (Adam)")
    ax.axhline(1.04, color="#8a909c", ls=":", lw=1)
    ax.text(300, 1.08, "vraie valeur E[ĝ²]", ha="right", fontsize=8, color="#5a606c")
    ax.set(title="(e) RMSprop : 2ᵉ moment biaisé au départ", xlabel="itération", ylabel="estimation de E[ĝ²]",
           ylim=(0, 1.35))
    ax.legend(fontsize=8, loc="lower right")


def panel_adam_floor(ax):
    # J(θ) = ½‖θ‖², gradient bruité (σ = 0.5)
    for label, k, ls in [("ε constant = 0.1", None, "-"), ("ε_t = 0.1/(1+0.03t)", 0.03, "--")]:
        rng = np.random.default_rng(21)
        opt, th, J = Adam(lr=0.1), np.array([3.0, 3.0]), []
        for t in range(800):
            if k:
                opt.lr = 0.1 / (1 + k * t)
            th = opt.step(th, lambda p: p + 0.5 * rng.standard_normal(2))
            J.append(0.5 * th @ th)
        J = np.array(J)
        smooth = np.convolve(J, np.ones(25) / 25, mode="valid")
        ax.semilogy(J, color=COLORS["adam"], ls=ls, lw=0.6, alpha=0.3)
        ax.semilogy(np.arange(24, 800), smooth, color=COLORS["adam"], ls=ls, lw=1.8, label=label + " (moy. glissante)")
    ax.set(title="(f) Adam (hors cours) : plancher de bruit", xlabel="itération", ylabel="J(θ)")
    ax.legend(fontsize=8)


CRIT = ["Minima\nlocaux", "Oscillations\n(variance)", "Sensibilité\nà ε", "Dépasse le\nminimum",
        "Pas effectif\n→ 0", "Biais au\ndémarrage", "Mémoire\nd'état", "Coût par\nMAJ", "Justif. théorique\nfaible"]
SCORE = {"batch": [3, 0, 2, 0, 0, 0, 0, 3, 0], "sgd": [1, 3, 3, 0, 0, 0, 0, 1, 0],
         "momentum": [1, 1, 2, 3, 0, 0, 1, 1, 0], "nesterov": [1, 1, 2, 2, 0, 0, 1, 1, 0],
         "adagrad": [2, 1, 1, 0, 3, 0, 1, 1, 0], "rmsprop": [2, 1, 1, 0, 0, 2, 1, 1, 0],
         "rmsprop_momentum": [1, 1, 1, 2, 0, 2, 2, 1, 2], "rmsprop_nesterov": [1, 1, 1, 1, 0, 2, 2, 1, 2],
         "adam": [1, 1, 1, 1, 0, 0, 2, 1, 0]}


def carte_limites():
    M = np.array(list(SCORE.values()))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(M, cmap="Blues", vmin=-0.4, vmax=3)
    ax.set_xticks(range(len(CRIT)), [c.replace("\n", " ") for c in CRIT], fontsize=8.5,
                  rotation=35, ha="left", rotation_mode="anchor")
    ax.set_yticks(range(len(SCORE)), [NAMES[k] for k in SCORE])
    for lbl, k in zip(ax.get_yticklabels(), SCORE):
        lbl.set_color(COLORS[k] if k != "batch" else "black"); lbl.set_fontweight("bold")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, M[i, j] or "·", ha="center", va="center",
                    color="white" if M[i, j] >= 2 else "#1b2a44", fontsize=10, fontweight="bold")
    ax.grid(False); ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Carte des limites (0 = absent · 3 = majeur) — synthèse des diapos 13 à 42", pad=12, loc="left")
    save(fig, "carte_limites.png")


def main():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, panel in zip(axes.flat, [panel_local_minima, panel_variance, panel_overshoot,
                                     panel_adagrad, panel_bias, panel_adam_floor]):
        panel(ax)
    fig.suptitle("Les limites de chaque algorithme, démontrées", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "limites.png")
    carte_limites()


if __name__ == "__main__":
    main()
