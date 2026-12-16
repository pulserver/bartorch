"""``apps.SenseUnfolding`` against the conjugate-gradient solve of the same system."""

from __future__ import annotations

import pytest
import torch

from bartorch import apps, linop, optim
from bartorch.optim._linear import CG

LAMBDA = 1e-3


def _lattice(grid, rows, shift):
    """Every ``rows``-th line along y, moved by ``shift`` per partition (CAIPI)."""
    pattern = torch.zeros(grid)
    for z in range(grid[0]):
        pattern[z, (z * shift) % rows :: rows] = 1
    return pattern


@pytest.mark.parametrize(
    "grid,pattern",
    [
        ((1, 32, 24), lambda g: _lattice(g, 2, 0)),
        ((8, 16, 12), lambda g: _lattice(g, 4, 1)),
        ((4, 20, 12), lambda g: _lattice(g, 2, 1)),
        ((3, 10, 6), lambda g: _lattice(g, 4, 1)),
    ],
    ids=["in-plane", "caipi", "multiband", "period-not-dividing"],
)
def test_unfolding_equals_the_converged_conjugate_gradient_solve(device, grid, pattern):
    generator = torch.Generator().manual_seed(0)
    maps = torch.randn(6, *grid, dtype=torch.complex64, generator=generator).to(device)
    truth = torch.randn(grid, dtype=torch.complex64, generator=generator).to(device)
    sampled = pattern(grid).to(torch.complex64).to(device)
    encoding = linop.CartesianSense(maps, grid, pattern=sampled, device=device)
    kspace = encoding(truth)

    unfolded = apps.SenseUnfolding(maps, sampled, LAMBDA)(kspace)
    solved = CG(lambda_=LAMBDA, maxiter=2000)(kspace, encoding)

    assert unfolded.device == kspace.device
    assert torch.linalg.vector_norm(unfolded - solved) <= 1e-5 * torch.linalg.vector_norm(solved)


def test_unfolding_keeps_host_data_on_the_host():
    grid = (2, 8, 8)
    maps = torch.randn(3, *grid, dtype=torch.complex64)
    unfolding = apps.SenseUnfolding(maps, _lattice(grid, 2, 1), LAMBDA)

    assert unfolding.inverse.device.type == "cpu"
    assert unfolding(torch.zeros(3, *grid, dtype=torch.complex64)).device.type == "cpu"


def test_a_partial_fourier_pattern_is_solved_on_its_completed_lattice_with_zero_filled_samples():
    grid = (4, 24, 12)
    generator = torch.Generator().manual_seed(1)
    maps = torch.randn(6, *grid, dtype=torch.complex64, generator=generator)
    truth = torch.randn(grid, dtype=torch.complex64, generator=generator)
    lattice = _lattice(grid, 2, 1).to(torch.complex64)
    partial = lattice.clone()
    partial[:, :6] = 0
    kspace = linop.CartesianSense(maps, grid, pattern=partial)(truth)

    unfolded = apps.SenseUnfolding(maps, partial, LAMBDA)(kspace)
    zero_filled = CG(lambda_=LAMBDA, maxiter=2000)(
        kspace, linop.CartesianSense(maps, grid, pattern=lattice)
    )

    assert torch.linalg.vector_norm(unfolded - zero_filled) <= 1e-5 * torch.linalg.vector_norm(
        zero_filled
    )


def test_an_aliasing_set_larger_than_max_set_is_refused():
    grid = (4, 16, 8)
    maps = torch.ones(2, *grid, dtype=torch.complex64)
    with pytest.raises(ValueError, match="max_set"):
        apps.SenseUnfolding(maps, _lattice(grid, 4, 1), LAMBDA, max_set=8)
