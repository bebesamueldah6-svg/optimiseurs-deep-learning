"""Les mêmes algorithmes, écrits comme de vrais optimiseurs PyTorch.

Ils héritent de torch.optim.Optimizer : on les utilise exactement comme
torch.optim.SGD ou torch.optim.Adam dans une boucle d'entraînement.

    opt = CourseAdam(model.parameters(), lr=1e-3)
    opt.zero_grad(); loss.backward(); opt.step()

Les variantes Nesterov ont besoin du gradient au point intérimaire θ + αv :
elles exigent donc une `closure` (comme torch.optim.LBFGS) qui recalcule la perte.
"""
from __future__ import annotations

import torch
from torch.optim import Optimizer


class CourseSGD(Optimizer):
    """SGD, avec momentum optionnel (diapos 15 et 22) : v ← αv − εĝ ; θ ← θ + v."""

    def __init__(self, params, lr=0.01, alpha=0.0):
        super().__init__(params, dict(lr=lr, alpha=alpha))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group["alpha"] == 0:
                    p.add_(p.grad, alpha=-group["lr"])
                    continue
                v = self.state[p].setdefault("v", torch.zeros_like(p))
                v.mul_(group["alpha"]).add_(p.grad, alpha=-group["lr"])
                p.add_(v)
        return loss


class _NesterovMixin:
    """Évalue le gradient au point intérimaire θ̄ = θ + αv, puis revient en θ."""

    def _gradient_at_lookahead(self, closure):
        if closure is None:
            raise RuntimeError("Nesterov a besoin d'une closure qui recalcule la perte.")
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    v = self.state[p].setdefault("v", torch.zeros_like(p))
                    p.add_(v, alpha=group["alpha"])          # θ → θ̄
        with torch.enable_grad():
            self.zero_grad()
            loss = closure()                                   # ḡ = ∇J(θ̄)
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.sub_(self.state[p]["v"], alpha=group["alpha"])  # θ̄ → θ
        return loss


class CourseNesterov(_NesterovMixin, Optimizer):
    """SGD + Nesterov (diapo 26)."""

    def __init__(self, params, lr=0.01, alpha=0.9):
        super().__init__(params, dict(lr=lr, alpha=alpha))

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._gradient_at_lookahead(closure)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                v = self.state[p]["v"]
                v.mul_(group["alpha"]).add_(p.grad, alpha=-group["lr"])
                p.add_(v)
        return loss


class CourseAdagrad(Optimizer):
    """Adagrad (diapo 30) : r ← r + ĝ⊙ĝ ; θ ← θ − ε/(δ+√r) ⊙ ĝ."""

    def __init__(self, params, lr=0.01, delta=1e-10):
        super().__init__(params, dict(lr=lr, delta=delta))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                r = self.state[p].setdefault("r", torch.zeros_like(p))
                r.addcmul_(p.grad, p.grad)
                p.addcdiv_(p.grad, r.sqrt().add_(group["delta"]), value=-group["lr"])
        return loss


class CourseRMSprop(Optimizer):
    """RMSprop (diapo 34), avec momentum optionnel (diapo 36).

    r ← ρr + (1−ρ)ĝ⊙ĝ ;  v ← αv − ε/(δ+√r) ⊙ ĝ ;  θ ← θ + v
    (α = 0 redonne RMSprop standard.)
    """

    def __init__(self, params, lr=0.01, rho=0.99, alpha=0.0, delta=1e-8):
        super().__init__(params, dict(lr=lr, rho=rho, alpha=alpha, delta=delta))

    def _update(self, p, group):
        st = self.state[p]
        r = st.setdefault("r", torch.zeros_like(p))
        r.mul_(group["rho"]).addcmul_(p.grad, p.grad, value=1 - group["rho"])
        scaled = p.grad / (r.sqrt() + group["delta"])
        if group["alpha"] == 0:
            p.add_(scaled, alpha=-group["lr"])
        else:
            v = st.setdefault("v", torch.zeros_like(p))
            v.mul_(group["alpha"]).add_(scaled, alpha=-group["lr"])
            p.add_(v)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, group)
        return loss


class CourseRMSpropNesterov(_NesterovMixin, CourseRMSprop):
    """RMSprop + Nesterov (diapo 38)."""

    def __init__(self, params, lr=0.01, rho=0.99, alpha=0.9, delta=1e-8):
        super().__init__(params, lr=lr, rho=rho, alpha=alpha, delta=delta)

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._gradient_at_lookahead(closure)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, group)
        return loss


class CourseAdam(Optimizer):
    """Adam (diapo 42), avec correction des biais des deux moments."""

    def __init__(self, params, lr=1e-3, rho1=0.9, rho2=0.999, delta=1e-8):
        super().__init__(params, dict(lr=lr, rho1=rho1, rho2=rho2, delta=delta))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                st["t"] = st.get("t", 0) + 1
                s = st.setdefault("s", torch.zeros_like(p))
                r = st.setdefault("r", torch.zeros_like(p))
                s.mul_(group["rho1"]).add_(p.grad, alpha=1 - group["rho1"])
                r.mul_(group["rho2"]).addcmul_(p.grad, p.grad, value=1 - group["rho2"])
                s_hat = s / (1 - group["rho1"] ** st["t"])
                r_hat = r / (1 - group["rho2"] ** st["t"])
                p.addcdiv_(s_hat, r_hat.sqrt().add_(group["delta"]), value=-group["lr"])
        return loss


def build(name: str, params, lr: float):
    """Construit l'optimiseur « maison » `name` avec les valeurs suggérées du cours."""
    table = {
        "sgd": lambda: CourseSGD(params, lr=lr),
        "momentum": lambda: CourseSGD(params, lr=lr, alpha=0.9),
        "nesterov": lambda: CourseNesterov(params, lr=lr, alpha=0.9),
        "adagrad": lambda: CourseAdagrad(params, lr=lr),
        "rmsprop": lambda: CourseRMSprop(params, lr=lr, rho=0.99),
        "rmsprop_momentum": lambda: CourseRMSprop(params, lr=lr, rho=0.99, alpha=0.9),
        "rmsprop_nesterov": lambda: CourseRMSpropNesterov(params, lr=lr, rho=0.99, alpha=0.9),
        "adam": lambda: CourseAdam(params, lr=lr),
    }
    return table[name]()
