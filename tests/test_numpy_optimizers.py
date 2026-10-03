import numpy as np
import pytest

from optim import ALL_OPTIMIZERS, Adagrad, Adam, Momentum, Nesterov, SGD, make
from optim.surfaces import SURFACES, run

A = np.diag([1.0, 10.0])
quad_grad = lambda th: A @ th          # J(θ) = ½ θᵀAθ, minimum en 0

LR = {"batch": 0.05, "sgd": 0.05, "momentum": 0.02, "nesterov": 0.02, "adagrad": 0.5,
      "rmsprop": 0.01, "rmsprop_momentum": 0.002, "rmsprop_nesterov": 0.002, "adam": 0.05}


@pytest.mark.parametrize("key", list(ALL_OPTIMIZERS))
def test_converge_sur_quadratique(key):
    opt = make(key, lr=LR[key])
    theta = np.array([3.0, -2.0])
    for _ in range(3000):
        theta = opt.step(theta, quad_grad)
    assert np.linalg.norm(theta) < 0.05, f"{key} n'a pas convergé : {theta}"


def test_sgd_un_pas_exact():
    th = SGD(lr=0.1).step(np.array([1.0, 1.0]), quad_grad)
    np.testing.assert_allclose(th, [0.9, 0.0])


def test_momentum_alpha_zero_egal_sgd():
    a, b = SGD(lr=0.03), Momentum(lr=0.03, alpha=0.0)
    ta = tb = np.array([2.0, 1.0])
    for _ in range(50):
        ta, tb = a.step(ta, quad_grad), b.step(tb, quad_grad)
    np.testing.assert_allclose(ta, tb)


def test_nesterov_evalue_au_point_interimaire():
    opt = Nesterov(lr=0.1, alpha=0.9)
    seen = []
    def g(th):
        seen.append(th.copy())
        return quad_grad(th)
    th = opt.step(np.array([1.0, 1.0]), g)
    v_avant = opt.v.copy()
    opt.step(th, g)
    np.testing.assert_allclose(seen[1], th + 0.9 * v_avant)   # θ̄ = θ + αv


def test_adagrad_pas_effectif_decroit():
    opt = Adagrad(lr=1.0)
    th = np.array([1.0, 1.0])
    pas = []
    for _ in range(100):
        th = opt.step(th, lambda t: np.ones(2))
        pas.append(opt.effective_lr()[0])
    assert pas[-1] < pas[0] / 9   # ≈ 1/√t


def test_adam_premier_pas_vaut_lr():
    # grâce à la correction du biais, le 1er pas d'Adam fait exactement ε par coordonnée
    th = Adam(lr=0.01).step(np.array([5.0, -5.0]), lambda t: np.array([123.0, -0.001]))
    np.testing.assert_allclose(th, [5.0 - 0.01, -5.0 + 0.01], rtol=1e-6)


def test_state_vectors():
    assert make("sgd", 0.1).state_vectors == 0
    assert make("momentum", 0.1).state_vectors == 1
    assert make("adam", 0.1).state_vectors == 2


def test_divergence_si_lr_trop_grand():
    path = run(SURFACES["ravine"], "sgd", lr_mult=3.0, sigma=0.0)
    assert len(path) < 301   # trajectoire interrompue


def test_lr_negatif_refuse():
    with pytest.raises(ValueError):
        SGD(lr=-1)
