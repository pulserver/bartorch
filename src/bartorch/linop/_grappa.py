"""Calibrated GRAPPA fills as linear operators on k-space."""

from __future__ import annotations

import torch

from bartorch.linop._base import LinearOperator

__all__ = ["Grappa", "SliceGrappa"]


def _vjp(forward, shape, y):
    """``A^H y`` of the linear map ``forward`` from ``shape``, by its autograd backward pass."""
    with torch.enable_grad():
        x = torch.zeros(shape, dtype=y.dtype, device=y.device, requires_grad=True)
        (grad,) = torch.autograd.grad(forward(x), x, y)
    return grad


class Grappa(LinearOperator):
    """Lattice GRAPPA: the samples a periodic Cartesian lattice skips filled from those it acquires.

    The domain is zero-filled ``(coils, *grid)`` k-space on the lattice of
    ``cell``; the codomain is the same k-space with every skipped sample the
    kernel's combination of the acquired samples around it
    (:func:`bartorch.tools.grappa`). The acquired samples pass unchanged and
    a skipped sample's own input value is ignored. The adjoint is the
    backward pass of the fill.

    Parameters
    ----------
    kernels : list of tuple
        From :func:`bartorch.tools.grappa_kernel` for ``cell``.
    cell : torch.Tensor
        Boolean sampling pattern of one lattice period
        (:func:`bartorch.tools.lattice_cell`).
    shape : tuple of int
        ``(coils, *grid)``.
    origin : tuple of int, default=None
        Grid index of the cell's first entry, per axis; ``None`` anchors the
        lattice at index 0 of every axis.
    """

    def __init__(self, kernels, cell: torch.Tensor, shape, origin=None):
        self.kernels = kernels
        self.cell = torch.as_tensor(cell, dtype=torch.bool).cpu()
        self.origin = None if origin is None else tuple(int(o) for o in origin)
        self.ishape = self.oshape = tuple(int(n) for n in shape)
        super().__init__()

    def forward(self, x, out=None):  # noqa: D102
        from bartorch.tools import grappa

        return grappa(x.reshape(self.ishape), self.kernels, self.cell, self.origin)

    def adjoint(self, y, out=None):  # noqa: D102
        return _vjp(self.forward, self.ishape, y.reshape(self.oshape))


class SliceGrappa(LinearOperator):
    """Split-slice GRAPPA: the bands of collapsed multiband k-space separated by calibrated kernels.

    The domain is ``(coils, lines, *rest)`` collapsed k-space on the lattice
    of the acquired lines; the codomain is ``(bands, coils, lines, *rest)``,
    each band still carrying the weight per line it was encoded with
    (:func:`bartorch.tools.slice_grappa`). The adjoint is the backward pass
    of the separation.

    Parameters
    ----------
    kernels : torch.Tensor
        ``(bands, coils, coils * prod(size))`` from
        :func:`bartorch.tools.slice_grappa_kernel`.
    size : tuple of int
        The kernels' extent along lines and the remaining axes.
    shape : tuple of int
        ``(coils, lines, *rest)``.
    """

    def __init__(self, kernels: torch.Tensor, size, shape):
        self.kernels = kernels
        self.size = tuple(int(n) for n in size)
        self.ishape = tuple(int(n) for n in shape)
        self.oshape = (int(kernels.shape[0]), *self.ishape)
        super().__init__()

    def forward(self, x, out=None):  # noqa: D102
        # The blocks of bartorch.tools.slice_grappa, gathered by torch so that
        # the backward pass, the adjoint, exists.
        x = x.reshape(self.ishape)
        pad = []
        for n in reversed(self.size):
            pad += [n // 2, n // 2]
        blocks = torch.nn.functional.pad(x.unsqueeze(0), pad).squeeze(0)
        for axis, n in enumerate(self.size, start=1):
            blocks = blocks.unfold(axis, n, 1)
        ndim = len(self.size)
        order = (*range(1, ndim + 1), 0, *range(ndim + 1, 2 * ndim + 1))
        rows = blocks.permute(order).reshape(-1, self.kernels.shape[-1])
        separated = torch.einsum("bcs,ns->bcn", self.kernels.to(x.device, x.dtype), rows)
        return separated.reshape(self.oshape)

    def adjoint(self, y, out=None):  # noqa: D102
        return _vjp(self.forward, self.ishape, y.reshape(self.oshape))
