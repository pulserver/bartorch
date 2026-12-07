"""SENSE unfolding on a periodic sampling lattice, solved in closed form per aliasing set."""

from __future__ import annotations

import math

import torch

from bartorch import linop

__all__ = ["SenseUnfolding"]


def _period(pattern: torch.Tensor, axis: int) -> int:
    n = pattern.shape[axis]
    for p in range(1, n + 1):
        if n % p == 0 and torch.equal(pattern, torch.roll(pattern, p, axis)):
            return p
    return n


class SenseUnfolding:
    """Tikhonov-regularised Cartesian SENSE, solved exactly on a periodic sampling lattice.

    On a pattern periodic with period ``p`` along each axis of an ``N``-point
    grid, the normal operator of :func:`bartorch.linop.CartesianSense` couples
    only voxels that lie ``N / p`` apart: the aliasing set of a voxel.  The
    solve of ``(A^H A + lambda_ I) x = A^H y`` then separates into one small
    system per aliasing set, of the set's size, whose inverses are formed once
    from the sensitivities and the pattern.  Each application is one adjoint
    of the encoding and a batched matrix product: the converged solution of
    the conjugate-gradient solve of the same system.

    Parameters
    ----------
    sensitivities : torch.Tensor
        Coil sensitivities ``(coils, *grid)``, ``grid`` ``(y, x)`` or
        ``(z, y, x)``.
    pattern : torch.Tensor
        Sampling pattern broadcast over one coil's samples, periodic along
        every axis of ``grid`` (an incomplete period, such as partial Fourier,
        is completed by the caller, whose omitted samples are then zero).
    lambda_ : float
        Tikhonov weight.

    Raises
    ------
    ValueError
        When a period does not divide its axis, which a periodic pattern rules
        out.
    """

    def __init__(self, sensitivities: torch.Tensor, pattern: torch.Tensor, lambda_: float):
        maps = sensitivities.to(torch.complex64)
        grid = tuple(maps.shape[1:])
        pattern = torch.broadcast_to(pattern.to(maps.device), grid).to(torch.complex64)
        self.grid = grid
        self.encoding = linop.CartesianSense(maps, grid, pattern=pattern, device=maps.device)
        periods = tuple(_period(pattern, a) for a in range(len(grid)))
        self.periods = periods
        steps = tuple(n // p for n, p in zip(grid, periods))
        members = math.prod(periods)
        self.steps = steps

        delta = torch.zeros(grid, dtype=torch.complex64, device=maps.device)
        delta[(0,) * len(grid)] = 1
        unit = linop.CartesianSense(
            torch.ones((1, *grid), dtype=torch.complex64, device=maps.device),
            grid,
            pattern=pattern,
            device=maps.device,
        )
        kernel = unit.normal(delta)

        offsets = torch.stack(
            torch.meshgrid(*(torch.arange(p, device=maps.device) for p in periods), indexing="ij"),
            -1,
        ).reshape(members, len(grid))
        lag = (offsets[:, None, :] - offsets[None, :, :]) % torch.tensor(
            periods, device=maps.device
        )
        index = tuple((lag[..., a] * steps[a]) % grid[a] for a in range(len(grid)))
        coupling = kernel[index]

        coils = maps.shape[0]
        blocks = self._sets(maps.reshape(coils, *grid))
        gram = torch.einsum("cir,ij,cjr->rij", blocks.conj(), coupling, blocks)
        gram = gram + float(lambda_) * torch.eye(members, dtype=gram.dtype, device=gram.device)
        self.inverse = torch.linalg.inv(gram)

    def _sets(self, volume: torch.Tensor) -> torch.Tensor:
        """``(..., *grid)`` regrouped as ``(..., members, sets)``: each column one aliasing set."""
        lead = volume.shape[: volume.ndim - len(self.grid)]
        split = []
        for p, s in zip(self.periods, self.steps):
            split += [p, s]
        shaped = volume.reshape(*lead, *split)
        n = len(lead)
        order = [n + 2 * a for a in range(len(self.grid))] + [
            n + 2 * a + 1 for a in range(len(self.grid))
        ]
        shaped = shaped.permute(*range(n), *order)
        return shaped.reshape(*lead, math.prod(self.periods), math.prod(self.steps))

    def _volume(self, sets: torch.Tensor) -> torch.Tensor:
        shaped = sets.reshape(*self.periods, *self.steps)
        d = len(self.grid)
        order = [i for a in range(d) for i in (a, d + a)]
        return shaped.permute(*order).reshape(self.grid)

    def __call__(self, kspace: torch.Tensor) -> torch.Tensor:
        """Return the image ``grid`` of the samples ``(coils, *grid)``."""
        adjoint = self.encoding.H(kspace.to(self.inverse.device, torch.complex64))
        sets = self._sets(adjoint)
        solved = torch.einsum("rij,jr->ir", self.inverse, sets)
        return self._volume(solved)
