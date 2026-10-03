"""Expérience 5 — Nos optimiseurs PyTorch face à torch.optim, sur un vrai réseau.

Données : chiffres manuscrits 8×8 de scikit-learn (1 797 images, 10 classes),
téléchargement inutile.
Réseau : structure de base du cours (diapo 88) — Linéaire (bias=False,
init. Kaiming uniforme) → BatchNorm → ReLU, deux fois, puis une couche de sortie.

Pour chaque algorithme, on entraîne le MÊME réseau (même initialisation, même
ordre des mini-batchs) avec notre version « maison » et avec la version
officielle de PyTorch quand elle existe. Les courbes doivent se superposer.
"""
import time

import numpy as np
import torch
from _style import COLORS, NAMES, RES, plt, save
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from optim.torch_optimizers import build

EPOCHS, M, SEED = 25, 32, 0
LR = {"sgd": 0.1, "momentum": 0.03, "nesterov": 0.03, "adagrad": 0.05, "rmsprop": 1e-3,
      "rmsprop_momentum": 3e-4, "rmsprop_nesterov": 3e-4, "adam": 1e-3}
TORCH = {
    "sgd": lambda p, lr: torch.optim.SGD(p, lr=lr),
    "momentum": lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
    "nesterov": lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9, nesterov=True),
    "adagrad": lambda p, lr: torch.optim.Adagrad(p, lr=lr, eps=1e-10),
    "rmsprop": lambda p, lr: torch.optim.RMSprop(p, lr=lr, alpha=0.99, eps=1e-8),
    "rmsprop_momentum": lambda p, lr: torch.optim.RMSprop(p, lr=lr, alpha=0.99, eps=1e-8, momentum=0.9),
    "adam": lambda p, lr: torch.optim.Adam(p, lr=lr),
}
NEEDS_CLOSURE = {"nesterov", "rmsprop_nesterov"}


def data():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0                                              # Min-Max : pixels dans [0, 1] (diapo 80)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    t = lambda a, dt: torch.tensor(a, dtype=dt)
    return t(Xtr, torch.float32), t(ytr, torch.long), t(Xte, torch.float32), t(yte, torch.long)


def make_net():
    torch.manual_seed(SEED)
    layers = []
    for i, o in [(64, 128), (128, 64)]:
        lin = nn.Linear(i, o, bias=False)
        nn.init.kaiming_uniform_(lin.weight, nonlinearity="relu")
        layers += [lin, nn.BatchNorm1d(o), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(64, 10))


def train(make_opt, needs_closure, Xtr, ytr, Xte, yte):
    net = make_net()
    opt = make_opt(net.parameters())
    gen = torch.Generator().manual_seed(SEED)
    hist = {"train_loss": [], "test_acc": []}
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(ytr), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), M):
            idx = perm[i:i + M]

            def closure():
                opt.zero_grad()
                loss = nn.functional.cross_entropy(net(Xtr[idx]), ytr[idx])
                loss.backward()
                return loss

            if needs_closure:
                loss = opt.step(closure)
            else:
                loss = closure()
                opt.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            acc = (net(Xte).argmax(1) == yte).float().mean().item()
        hist["train_loss"].append(tot / len(ytr))
        hist["test_acc"].append(acc)
    hist["sec_per_epoch"] = (time.perf_counter() - t0) / EPOCHS
    return hist


def main():
    Xtr, ytr, Xte, yte = data()
    print(f"Chiffres 8×8 : {len(ytr)} entraînement · {len(yte)} test")
    results = {}
    for key, lr in LR.items():
        ours = train(lambda p, k=key, l=lr: build(k, p, l), key in NEEDS_CLOSURE, Xtr, ytr, Xte, yte)
        ref = train(lambda p, k=key, l=lr: TORCH[k](p, l), False, Xtr, ytr, Xte, yte) if key in TORCH else None
        results[key] = (ours, ref)
        print(f"  {NAMES[key]:20s} maison {ours['test_acc'][-1]:.3f}"
              + (f" · torch.optim {ref['test_acc'][-1]:.3f}" if ref else " · (pas d'équivalent dans torch.optim)"))

    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True)
    for ax, (key, (ours, ref)) in zip(axes.flat, results.items()):
        ax.plot(ours["train_loss"], color=COLORS[key], lw=2.2, label="version maison")
        if ref:
            ax.plot(ref["train_loss"], color="black", lw=1.1, ls=(0, (3, 2)), label="torch.optim")
        ax.set_yscale("log")
        ax.set_title(f"{NAMES[key]}  (ε = {LR[key]:g})", color=COLORS[key])
        ax.text(0.97, 0.9, f"test : {ours['test_acc'][-1]:.1%}", transform=ax.transAxes, ha="right", fontsize=9)
        ax.set_xlabel("époque")
    for ax in axes[:, 0]:
        ax.set_ylabel("perte d'entraînement")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Réseau PyTorch (Linéaire → BN → ReLU ×2) sur les chiffres 8×8 : version maison vs torch.optim",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "pytorch_maison_vs_officiel.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, (ours, _) in results.items():
        ax.plot(ours["test_acc"], color=COLORS[key], label=NAMES[key])
    ax.set(title="Exactitude en test au fil des époques (versions maison)", xlabel="époque",
           ylabel="exactitude", ylim=(0.8, 1.0))
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    save(fig, "pytorch_exactitude.png")

    lines = ["| Algorithme | ε | Exactitude test (maison) | Exactitude test (torch.optim) | s / époque (maison) |",
             "|---|---|---|---|---|"]
    for key, (ours, ref) in results.items():
        ref_acc = f"{ref['test_acc'][-1]:.3f}" if ref else "—"
        lines.append(f"| {NAMES[key]} | {LR[key]:g} | {ours['test_acc'][-1]:.3f} | {ref_acc} | "
                     f"{ours['sec_per_epoch']:.3f} |")
    (RES / "pytorch.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
