"""SENSE unfolding on a periodic sampling lattice, solved in closed form per aliasing set."""

from __future__ import annotations

import math

import torch

from bartorch import linop

__all__ = ["SenseUnfolding"]

_CHUNK_ELEMENTS = 1 << 24


def _period(pattern: torch.Tensor, axis: int) -> int:
    """Smallest period dividing the axis that the pattern repeats with in its acquired range."""
    n = pattern.shape[axis]
    others = tuple(a for a in range(pattern.ndim) if a != axis)
    lines = (pattern.any(dim=others) if others else pattern).nonzero().flatten()
    index = torch.arange(n, device=pattern.device)
    if lines.numel():
        inside = (index >= lines.min()) & (index <= lines.max())
    else:
        inside = torch.ones(n, dtype=torch.bool, device=pattern.device)
    for p in range(1, n + 1):
        if n % p:
            continue
        both = inside & inside[(index + p) % n] & (index + p < n)
        moved = torch.roll(pattern, -p, axis)
        shape = [1] * pattern.ndim
        shape[axis] = n
        if torch.equal(pattern & both.reshape(shape), moved & both.reshape(shape)):
            return p
    return n


def _lattice(pattern: torch.Tensor, periods: tuple[int, ...]) -> torch.Tensor:
    """The pattern repeated with its periods over the whole grid."""
    lattice = pattern.clone()
    for axis, p in enumerate(periods):
        for _ in range(pattern.shape[axis] // p):
            grown = lattice | torch.roll(lattice, p, axis) | torch.roll(lattice, -p, axis)
            if torch.equal(grown, lattice):
                break
            lattice = grown
    return lattice


class SenseUnfolding:
    """Tikhonov-regularised Cartesian SENSE, solved exactly on a periodic sampling lattice.

    On a pattern periodic with period ``p`` along each axis of an ``N``-point
    grid, the normal operator of :func:`bartorch.linop.CartesianSense` couples
    only voxels that lie ``N / p`` apart: the aliasing set of a voxel.  The
    solve of ``(A^H A + lambda_ I) x = A^H y`` then separates into one small
    system per aliasing set, of the set's size, whose inverses are formed once
    from the sensitivities and the pattern.  Each application is one adjoint
    of the encoding and a batched matrix product: the converged solution of
    the conjugate-gradient solve of the same system.  A pattern without a
    period shorter than its axis makes that axis one aliasing set, and the
    systems grow with the product of the periods.

    Parameters
    ----------
    sensitivities : torch.Tensor
        Coil sensitivities ``(coils, *grid)``, ``grid`` ``(y, x)`` or
        ``(z, y, x)``.
    pattern : torch.Tensor
        Sampling pattern broadcast over one coil's samples, periodic along every
        axis of ``grid`` inside its acquired range.
    lambda_ : float
        Tikhonov weight.
    max_set : int, default=None
        Largest aliasing set accepted; ``None`` accepts any.

    Raises
    ------
    ValueError
        When an aliasing set holds more than ``max_set`` voxels.

    Notes
    -----
    ``pattern``: The lattice is completed over the whole grid, and samples it holds
    that the pattern omits, such as the lines partial Fourier skips, are taken as
    zero: the zero-filled solve.

    Examples
    --------
    >>> import torch
    >>> from bartorch import apps, tools
    >>> kspace = tools.phantom(32, coils=4, kspace=True)
    >>> maps = tools.ecalib(kspace, maps=1)[:, 0]
    >>> pattern = torch.zeros(32, 32)
    >>> pattern[::2] = 1
    >>> unfold = apps.SenseUnfolding(maps, pattern, 0.01)
    >>> unfold(kspace[:, 0] * pattern).shape
    torch.Size([32, 32])
    """

    def __init__(
        self,
        sensitivities: torch.Tensor,
        pattern: torch.Tensor,
        lambda_: float,
        max_set: int | None = None,
    ):
        maps = sensitivities.to(torch.complex64)
        grid = tuple(maps.shape[1:])
        acquired = torch.broadcast_to(pattern.to(maps.device) != 0, grid)
        periods = tuple(_period(acquired, a) for a in range(len(grid)))
        pattern = _lattice(acquired, periods).to(torch.complex64)
        self.grid = grid
        self.encoding = linop.CartesianSense(maps, grid, pattern=pattern, device=maps.device)
        self.periods = periods
        steps = tuple(n // p for n, p in zip(grid, periods))
        members = math.prod(periods)
        if max_set is not None and members > max_set:
            raise ValueError(
                f"aliasing sets of {members} voxels (periods {periods}) exceed max_set={max_set}"
            )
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
        blocks = self._sets(maps.reshape(coils, *grid)).permute(2, 0, 1)
        sets = blocks.shape[0]
        ridge = float(lambda_) * torch.eye(members, dtype=maps.dtype, device=maps.device)
        self.inverse = torch.empty((sets, members, members), dtype=maps.dtype, device=maps.device)
        chunk = max(1, _CHUNK_ELEMENTS // (members * max(members, coils)))
        for start in range(0, sets, chunk):
            block = blocks[start : start + chunk]
            gram = coupling * (block.mH @ block) + ridge
            self.inverse[start : start + chunk] = torch.cholesky_inverse(
                torch.linalg.cholesky(gram)
            )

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
        solved = (self.inverse @ sets.T.unsqueeze(-1)).squeeze(-1).T
        return self._volume(solved)
