"""Paysages de coût 2D pour visualiser les trajectoires des optimiseurs.

Chaque surface illustre une difficulté évoquée dans le cours :
    - ravine      : courbures très différentes selon les axes (diapo 23)
    - rosenbrock  : vallée étroite et courbe
    - local_minima: un puits local et un minimum global (diapo 13)
    - saddle      : point selle où le gradient est presque nul
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Surface:
    name: str
    J: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    box: tuple[float, float, float, float]          # xmin, xmax, ymin, ymax
    start: np.ndarray
    minimum: np.ndarray
    lr: dict = field(default_factory=dict)          # ε conseillé par famille
    noise: float = 0.25                              # écart-type du bruit « mini-batch »

    def stochastic_grad(self, rng: np.random.Generator, sigma: float = 1.0):
        """Renvoie grad_fn(θ) = ∇J(θ) + bruit : imite un gradient de mini-batch."""
        def grad_fn(theta):
            return self.grad(theta) + sigma * self.noise * rng.standard_normal(theta.shape)
        return grad_fn

    def J_grid(self, n: int = 300):
        x0, x1, y0, y1 = self.box
        X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        Z = np.vectorize(lambda a, b: self.J(np.array([a, b])))(X, Y)
        return X, Y, Z


def _ravine():
    J = lambda p: 0.05 * p[0] ** 2 + 2 * p[1] ** 2
    g = lambda p: np.array([0.1 * p[0], 4 * p[1]])
    return Surface("Ravin allongé", J, g, (-6, 6, -3, 3), np.array([-5.2, 2.2]),
                   np.array([0.0, 0.0]), {"grad": 0.2, "adaptive": 0.1}, 0.25)


def _rosenbrock():
    J = lambda p: (1 - p[0]) ** 2 + 10 * (p[1] - p[0] ** 2) ** 2
    g = lambda p: np.array([-2 * (1 - p[0]) - 40 * p[0] * (p[1] - p[0] ** 2),
                            20 * (p[1] - p[0] ** 2)])
    return Surface("Vallée de Rosenbrock", J, g, (-2, 2, -1, 3), np.array([-1.6, 2.6]),
                   np.array([1.0, 1.0]), {"grad": 0.008, "adaptive": 0.05}, 2.0)


def _local_minima():
    def J(p):
        x, y = p
        return (0.06 * (x * x + y * y)
                - 2.0 * np.exp(-((x - 2) ** 2 + (y + 1.5) ** 2) / 1.2)
                - 0.9 * np.exp(-((x + 1.2) ** 2 + (y - 0.8) ** 2) / 0.5))

    def g(p):
        x, y = p
        a = np.exp(-((x - 2) ** 2 + (y + 1.5) ** 2) / 1.2)
        b = np.exp(-((x + 1.2) ** 2 + (y - 0.8) ** 2) / 0.5)
        return np.array([0.12 * x + 2 * a * 2 * (x - 2) / 1.2 + 0.9 * b * 2 * (x + 1.2) / 0.5,
                         0.12 * y + 2 * a * 2 * (y + 1.5) / 1.2 + 0.9 * b * 2 * (y - 0.8) / 0.5])

    s = Surface("Minima locaux", J, g, (-4, 4, -3.5, 3.5), np.array([-3.4, 2.8]),
                np.array([0.0, 0.0]), {"grad": 0.3, "adaptive": 0.08}, 0.25)
    # minimum global trouvé numériquement
    p = np.array([2.0, -1.5])
    for _ in range(5000):
        p = p - 0.01 * g(p)
    s.minimum = p
    return s


def _saddle():
    J = lambda p: 0.5 * p[0] ** 2 + 0.25 * p[1] ** 4 - 0.5 * p[1] ** 2 + 0.25
    g = lambda p: np.array([p[0], p[1] ** 3 - p[1]])
    return Surface("Point selle", J, g, (-2.5, 2.5, -2, 2), np.array([-2.2, 4e-4]),
                   np.array([0.0, 1.0]), {"grad": 0.1, "adaptive": 0.05}, 0.15)


SURFACES = {"ravine": _ravine(), "rosenbrock": _rosenbrock(),
            "local_minima": _local_minima(), "saddle": _saddle()}

ADAPTIVE = {"adagrad", "rmsprop", "rmsprop_momentum", "rmsprop_nesterov", "adam"}


def run(surface: Surface, key: str, n_iter: int = 300, lr_mult: float = 1.0,
        sigma: float = 1.0, seed: int = 0, start=None):
    """Lance un optimiseur sur une surface et renvoie la trajectoire (n, 2).

    BatchGD reçoit le gradient exact ; les autres un gradient bruité.
    La trajectoire s'arrête si l'optimiseur diverge.
    """
    from .numpy_optimizers import make

    family = "adaptive" if key in ADAPTIVE else "grad"
    opt = make(key, lr=surface.lr[family] * lr_mult)
    rng = np.random.default_rng(seed)
    grad_fn = surface.grad if key == "batch" else surface.stochastic_grad(rng, sigma)
    theta = np.array(surface.start if start is None else start, dtype=float)
    path = [theta.copy()]
    for _ in range(n_iter):
        theta = opt.step(theta, grad_fn)
        if not np.all(np.isfinite(theta)) or np.abs(theta).max() > 1e4:
            break
        path.append(theta.copy())
    return np.array(path)
