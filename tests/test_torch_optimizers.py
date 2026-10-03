"""Nos optimiseurs « maison » doivent reproduire torch.optim quand les règles coïncident."""
import pytest

torch = pytest.importorskip("torch")

from optim.torch_optimizers import (CourseAdagrad, CourseAdam, CourseNesterov, CourseRMSprop,
                                    CourseRMSpropNesterov, CourseSGD)


def _train(make_opt, steps=60, closure_needed=False, seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    X, y = torch.randn(64, 5), torch.randn(64, 1)
    opt = make_opt(model.parameters())

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(X), y)
        loss.backward()
        return loss

    for _ in range(steps):
        if closure_needed:
            opt.step(closure)
        else:
            closure()
            opt.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()]), closure().item()


PAIRS = {
    "sgd": (lambda p: CourseSGD(p, lr=0.05), lambda p: torch.optim.SGD(p, lr=0.05)),
    "momentum": (lambda p: CourseSGD(p, lr=0.05, alpha=0.9),
                 lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
    "adagrad": (lambda p: CourseAdagrad(p, lr=0.05, delta=1e-10),
                lambda p: torch.optim.Adagrad(p, lr=0.05, eps=1e-10)),
    "rmsprop": (lambda p: CourseRMSprop(p, lr=0.01, rho=0.99, delta=1e-8),
                lambda p: torch.optim.RMSprop(p, lr=0.01, alpha=0.99, eps=1e-8)),
    "rmsprop_momentum": (lambda p: CourseRMSprop(p, lr=0.005, rho=0.99, alpha=0.9, delta=1e-8),
                         lambda p: torch.optim.RMSprop(p, lr=0.005, alpha=0.99, eps=1e-8, momentum=0.9)),
    "adam": (lambda p: CourseAdam(p, lr=0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
}


@pytest.mark.parametrize("name", list(PAIRS))
def test_identique_a_torch(name):
    ours, ref = PAIRS[name]
    a, _ = _train(ours)
    b, _ = _train(ref)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("make_opt", [lambda p: CourseNesterov(p, lr=0.05),
                                      lambda p: CourseRMSpropNesterov(p, lr=0.005)])
def test_nesterov_fait_baisser_la_perte(make_opt):
    _, before = _train(make_opt, steps=0, closure_needed=True)
    _, after = _train(make_opt, steps=100, closure_needed=True)
    assert after < 0.7 * before


def test_nesterov_exige_closure():
    p = [torch.nn.Parameter(torch.ones(2))]
    with pytest.raises(RuntimeError):
        CourseNesterov(p).step()
