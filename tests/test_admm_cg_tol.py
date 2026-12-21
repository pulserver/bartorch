"""Accuracy of the ADMM x-update on a system with a weak second mode."""

import pytest
import torch

from bartorch import linop, optim, priors


def test_cg_tolerance():
    d = torch.tensor([1, 0.3], dtype=torch.complex64)
    op = linop.Diagonal(d, d.shape)
    y = torch.tensor([1, 0.001], dtype=d.dtype)

    def update(**kwargs):
        block = optim.ADMMBlock([priors.L1(0.01)], rho=0.5, cg_maxiter=2, **kwargs)
        return block(block.start(y, op), op)

    default = update()
    fixed = update(cg_tol=0.0)
    assert default.invokes == 1
    assert fixed.invokes == 2
    torch.testing.assert_close(default.x, update(cg_tol=1e-3).x)
    torch.testing.assert_close(fixed.x, d * y / (d.abs().square() + 0.5), atol=1e-7, rtol=1e-6)
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cg_tol"):
            update(cg_tol=invalid)
