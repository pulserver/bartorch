"""The SPIRiT self-consistency of multichannel k-space as a linear operator."""

from __future__ import annotations

import torch

from bartorch.linop._base import LinearOperator
from bartorch.linop._basic import FFT, Identity
from bartorch.linop._shape import Reshape
from bartorch.linop._signal import Matrix

__all__ = ["SPIRiT"]


def _spirit_consistency(kernel: torch.Tensor, grid: tuple[int, ...]) -> LinearOperator:
    """Apply a fitted SPIRiT kernel minus identity."""
    from bartorch.tools._grappa import spirit_weights

    grid = tuple(grid)
    coils = kernel.shape[0]
    shape = (coils, *grid)
    axes = tuple(range(1, len(shape)))
    weights = spirit_weights(kernel, grid)
    mix = (
        Reshape(shape, (coils, 1, *grid))
        @ Matrix(weights, (coils, 1, *grid), (1, coils, *grid))
        @ Reshape((1, coils, *grid), shape)
    )
    return FFT(shape, axes) @ mix @ FFT(shape, axes, inverse=True) - Identity(shape)


def SPIRiT(calibration: torch.Tensor, grid_shape, kernel_size=5, lambda_=1e-3) -> LinearOperator:  # noqa: N802
    """Calibrate a SPIRiT self-consistency operator G - I.

    Calibration uses fully sampled ACS ``(coils, *spatial)``. The returned
    operator acts on centred, unitary k-space ``(coils, *grid_shape)``.

    Parameters
    ----------
    calibration : torch.Tensor
        Fully sampled coil-first ACS.
    grid_shape : tuple
        Spatial grid of the target k-space.
    kernel_size : int or tuple, default=5
        Calibration kernel extent.
    lambda_ : float, default=0.001
        Relative calibration regularization.

    Returns
    -------
    LinearOperator
        Self-consistency residual operator.

    Examples
    --------
    >>> from bartorch import linop, tools
    >>> kspace = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> model = linop.SPIRiT(kspace[:, 6:18, 6:18], (24, 24))
    >>> tuple(model.oshape)
    (4, 24, 24)
    """
    from bartorch.tools._grappa import spirit_kernel

    return _spirit_consistency(spirit_kernel(calibration, kernel_size, lambda_), grid_shape)
