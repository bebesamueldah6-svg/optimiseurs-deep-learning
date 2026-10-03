"""Les 9 algorithmes du cours, en NumPy pur.

Chaque optimiseur suit exactement les formules des diapositives :
    - theta : vecteur de paramètres (np.ndarray)
    - grad_fn(theta) : renvoie le gradient (exact pour BatchGD, estimé sur un
      mini-batch pour les autres)

Usage :
    opt = Adam(lr=0.01)
    for t in range(n_iter):
        theta = opt.step(theta, grad_fn)

On passe `grad_fn` (et non le gradient déjà calculé) parce que Nesterov
évalue le gradient en un point intermédiaire θ + αv, pas en θ.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

GradFn = Callable[[np.ndarray], np.ndarray]


class Optimizer:
    """Classe de base : garde l'état (vélocité, accumulateurs) et le compteur t."""

    name = "Optimizer"

    def __init__(self, lr: float):
        if lr <= 0:
            raise ValueError("Le taux d'apprentissage ε doit être > 0")
        self.lr = lr
        self.t = 0

    def reset(self) -> None:
        """Remet l'état interne à zéro (à appeler avant une nouvelle optimisation)."""
        self.t = 0
        for attr in ("v", "r", "s"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _zeros_like(self, attr: str, theta: np.ndarray) -> np.ndarray:
        if getattr(self, attr, None) is None:
            setattr(self, attr, np.zeros_like(theta, dtype=float))
        return getattr(self, attr)

    def step(self, theta: np.ndarray, grad_fn: GradFn) -> np.ndarray:
        self.t += 1
        return self._step(np.asarray(theta, dtype=float), grad_fn)

    def _step(self, theta: np.ndarray, grad_fn: GradFn) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @property
    def state_vectors(self) -> int:
        """Nombre de vecteurs de la taille de θ que l'optimiseur doit stocker."""
        return 0

    def __repr__(self) -> str:
        return f"{self.name}(lr={self.lr})"


# --------------------------------------------------------------------------
# 1. Descente du gradient par batch  (diapos 12-14)
#    d = ε · ∇J(θ)  calculé sur TOUS les exemples ;  θ ← θ − d
# --------------------------------------------------------------------------
class SGD(Optimizer):
    """2. Descente du gradient stochastique (diapo 15) : θ ← θ − ε · ĝ."""

    name = "SGD"

    def _step(self, theta, grad_fn):
        g = grad_fn(theta)
        return theta - self.lr * g


class BatchGD(SGD):
    """1. Descente par batch : même règle que SGD, mais grad_fn renvoie le
    gradient exact calculé sur toutes les données (voir experiments/)."""

    name = "Batch GD"


# --------------------------------------------------------------------------
# 3. SGD + Momentum  (diapo 22)
#    v ← αv − ε ĝ ;  θ ← θ + v
# --------------------------------------------------------------------------
class Momentum(Optimizer):
    name = "SGD + Momentum"

    def __init__(self, lr: float, alpha: float = 0.9):
        super().__init__(lr)
        self.alpha = alpha
        self.v = None

    def _step(self, theta, grad_fn):
        v = self._zeros_like("v", theta)
        g = grad_fn(theta)
        self.v = self.alpha * v - self.lr * g
        return theta + self.v

    @property
    def state_vectors(self):
        return 1


# --------------------------------------------------------------------------
# 4. SGD + Nesterov  (diapo 26)
#    θ̄ ← θ + αv ;  ḡ = ∇J(θ̄) ;  v ← αv − ε ḡ ;  θ ← θ + v
# --------------------------------------------------------------------------
class Nesterov(Momentum):
    name = "SGD + Nesterov"

    def _step(self, theta, grad_fn):
        v = self._zeros_like("v", theta)
        theta_bar = theta + self.alpha * v          # point intérimaire
        g_bar = grad_fn(theta_bar)                  # gradient évalué « en avance »
        self.v = self.alpha * v - self.lr * g_bar
        return theta + self.v


# --------------------------------------------------------------------------
# 5. Adagrad  (diapo 30)
#    r ← r + ĝ⊙ĝ ;  θ ← θ − ε/(δ+√r) ⊙ ĝ
# --------------------------------------------------------------------------
class Adagrad(Optimizer):
    name = "Adagrad"

    def __init__(self, lr: float, delta: float = 1e-7):
        super().__init__(lr)
        self.delta = delta
        self.r = None

    def _step(self, theta, grad_fn):
        r = self._zeros_like("r", theta)
        g = grad_fn(theta)
        self.r = r + g * g                          # accumulation SANS oubli
        return theta - self.lr / (self.delta + np.sqrt(self.r)) * g

    def effective_lr(self) -> np.ndarray:
        """Pas effectif ε/(δ+√r) de chaque paramètre (tend vers 0 : limite d'Adagrad)."""
        return self.lr / (self.delta + np.sqrt(self.r))

    @property
    def state_vectors(self):
        return 1


# --------------------------------------------------------------------------
# 6. RMSprop  (diapo 34)
#    r ← ρr + (1−ρ) ĝ⊙ĝ ;  θ ← θ − ε/(δ+√r) ⊙ ĝ
# --------------------------------------------------------------------------
class RMSprop(Adagrad):
    name = "RMSprop"

    def __init__(self, lr: float, rho: float = 0.99, delta: float = 1e-7):
        super().__init__(lr, delta)
        self.rho = rho

    def _step(self, theta, grad_fn):
        r = self._zeros_like("r", theta)
        g = grad_fn(theta)
        self.r = self.rho * r + (1 - self.rho) * g * g   # moyenne mobile exponentielle
        return theta - self.lr / (self.delta + np.sqrt(self.r)) * g


# --------------------------------------------------------------------------
# 7. RMSprop + Momentum  (diapo 36)
#    r ← ρr + (1−ρ)ĝ⊙ĝ ;  v ← αv − ε/(δ+√r) ⊙ ĝ ;  θ ← θ + v
# --------------------------------------------------------------------------
class RMSpropMomentum(RMSprop):
    name = "RMSprop + Momentum"

    def __init__(self, lr: float, rho: float = 0.99, alpha: float = 0.9, delta: float = 1e-7):
        super().__init__(lr, rho, delta)
        self.alpha = alpha
        self.v = None

    def _scaled_velocity(self, theta, g):
        r = self._zeros_like("r", theta)
        v = self._zeros_like("v", theta)
        self.r = self.rho * r + (1 - self.rho) * g * g
        self.v = self.alpha * v - self.lr / (self.delta + np.sqrt(self.r)) * g
        return theta + self.v

    def _step(self, theta, grad_fn):
        return self._scaled_velocity(theta, grad_fn(theta))

    @property
    def state_vectors(self):
        return 2


# --------------------------------------------------------------------------
# 8. RMSprop + Nesterov  (diapo 38)
#    θ̄ ← θ + αv ;  ḡ = ∇J(θ̄) ;  puis comme RMSprop + Momentum avec ḡ
# --------------------------------------------------------------------------
class RMSpropNesterov(RMSpropMomentum):
    name = "RMSprop + Nesterov"

    def _step(self, theta, grad_fn):
        v = self._zeros_like("v", theta)
        g_bar = grad_fn(theta + self.alpha * v)
        return self._scaled_velocity(theta, g_bar)


# --------------------------------------------------------------------------
# 9. Adam  (diapo 42)
#    s ← ρ₁s + (1−ρ₁)ĝ            (1er moment)
#    r ← ρ₂r + (1−ρ₂)ĝ⊙ĝ          (2e moment)
#    ŝ = s/(1−ρ₁ᵗ),  r̂ = r/(1−ρ₂ᵗ)  (correction des biais)
#    θ ← θ − ε ŝ/(√r̂ + δ)
# --------------------------------------------------------------------------
class Adam(Optimizer):
    name = "Adam"

    def __init__(self, lr: float, rho1: float = 0.9, rho2: float = 0.999, delta: float = 1e-8):
        super().__init__(lr)
        self.rho1, self.rho2, self.delta = rho1, rho2, delta
        self.s = None
        self.r = None

    def _step(self, theta, grad_fn):
        s = self._zeros_like("s", theta)
        r = self._zeros_like("r", theta)
        g = grad_fn(theta)
        self.s = self.rho1 * s + (1 - self.rho1) * g
        self.r = self.rho2 * r + (1 - self.rho2) * g * g
        s_hat = self.s / (1 - self.rho1 ** self.t)
        r_hat = self.r / (1 - self.rho2 ** self.t)
        return theta - self.lr * s_hat / (np.sqrt(r_hat) + self.delta)

    @property
    def state_vectors(self):
        return 2


ALL_OPTIMIZERS = {
    "batch": BatchGD,
    "sgd": SGD,
    "momentum": Momentum,
    "nesterov": Nesterov,
    "adagrad": Adagrad,
    "rmsprop": RMSprop,
    "rmsprop_momentum": RMSpropMomentum,
    "rmsprop_nesterov": RMSpropNesterov,
    "adam": Adam,
}


def make(key: str, lr: float, **kwargs) -> Optimizer:
    """Fabrique un optimiseur à partir de sa clé (ex. make("adam", lr=0.01))."""
    try:
        return ALL_OPTIMIZERS[key](lr=lr, **kwargs)
    except KeyError as exc:
        raise KeyError(f"Optimiseur inconnu : {key}. Choix : {list(ALL_OPTIMIZERS)}") from exc
