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
    """Calibrated lattice GRAPPA interpolation on Cartesian k-space.

    Parameters
    ----------
    calibration : torch.Tensor
        Fully sampled ACS, shaped ``(coils, *spatial)``.
    sampling_mask : torch.Tensor
        Boolean acquisition mask ``(*grid)``, without the coil axis.
    kernel_size : int or tuple, default=5
        Kernel extent along each spatial axis. A tuple entry of None uses
        one for a fully sampled axis, otherwise the smallest odd extent
        strictly larger than its lattice period.
    lambda_ : float, default=1e-3
        Relative least-squares regularization.

    Notes
    -----
    Acquired lattice samples pass unchanged. The adjoint is the backward
    pass of the interpolation. Partial Fourier support is separate from
    the inferred periodic sampling lattice.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> acs = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> mask = torch.zeros(24, 24, dtype=torch.bool)
    >>> mask[::2] = True
    >>> model = linop.Grappa(acs[:, 6:18, 6:18], mask, kernel_size=3)
    >>> model.matches_sampling(mask)
    True
    """

    def __init__(self, calibration, sampling_mask, kernel_size=5, lambda_=1e-3):
        from bartorch.tools._grappa import grappa_kernel, lattice_cell

        mask = torch.as_tensor(sampling_mask, dtype=torch.bool, device="cpu")
        if calibration.ndim != mask.ndim + 1:
            raise ValueError("calibration and sampling mask spatial ranks differ")
        self._cell = lattice_cell(mask)
        if not isinstance(kernel_size, int):
            if len(kernel_size) != mask.ndim:
                raise ValueError("kernel_size must have one entry per spatial axis")
            kernel_size = tuple(
                (1 if period == 1 else period + 1 + period % 2) if n is None else n
                for n, period in zip(kernel_size, self._cell.shape)
            )
        self._kernels = grappa_kernel(calibration, self._cell, kernel_size, lambda_)
        self.ishape = self.oshape = (calibration.shape[0], *mask.shape)
        super().__init__()

    def matches_sampling(self, sampling_mask):
        """Check whether the grid and periodic sampling lattice match the calibration.

        Parameters
        ----------
        sampling_mask : torch.Tensor
            Boolean mask on the Cartesian acquisition grid.

        Returns
        -------
        bool
            True if the inferred lattice and grid match.
        """
        from bartorch.tools._grappa import lattice_cell

        mask = torch.as_tensor(sampling_mask, dtype=torch.bool, device="cpu")
        return (
            tuple(mask.shape) == self.ishape[1:]
            and bool(mask.any())
            and torch.equal(self._cell, lattice_cell(mask))
        )

    def forward(self, x, out=None):  # noqa: D102
        from bartorch.tools._grappa import grappa

        return grappa(x.reshape(self.ishape), self._kernels, self._cell)

    def adjoint(self, y, out=None):  # noqa: D102
        return _vjp(self.forward, self.ishape, y.reshape(self.oshape))


class SliceGrappa(LinearOperator):
    """Calibrated split-slice GRAPPA for collapsed multiband k-space.

    Parameters
    ----------
    calibration : torch.Tensor
        Single-band references ``(bands, coils, lines, *rest)``.
    encoding : torch.Tensor
        Complex slice encoding weights (bands, lines).
    kernel_size : int or tuple, default=(3, 5)
        Kernel extent along lines and remaining spatial axes.
    lambda_ : float, default=1e-3
        Relative least-squares regularization.

    Notes
    -----
    Output bands retain their line-dependent encoding weights.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> bands = torch.stack([tools.phantom(24, coils=4, kspace=True)[:, 0]] * 2)
    >>> encoding = torch.ones(2, 24, dtype=torch.complex64)
    >>> encoding[1, 1::2] = -1
    >>> model = linop.SliceGrappa(bands, encoding, kernel_size=(3, 3))
    >>> tuple(model.oshape)
    (2, 4, 24, 24)
    """

    def __init__(self, calibration, encoding, kernel_size=(3, 5), lambda_=1e-3):
        from bartorch.tools._grappa import slice_grappa_kernel

        self.kernels = slice_grappa_kernel(calibration, encoding, kernel_size, lambda_)
        self.size = (
            (kernel_size,) * (calibration.ndim - 2)
            if isinstance(kernel_size, int)
            else tuple(kernel_size)
        )
        self.ishape = tuple(calibration.shape[1:])
        self.oshape = tuple(calibration.shape)
        super().__init__()

    def forward(self, x, out=None):  # noqa: D102
        # The blocks of bartorch.tools._grappa.slice_grappa, gathered by torch so that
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
