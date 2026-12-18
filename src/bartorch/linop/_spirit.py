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

    Calibration uses fully sampled ACS (coils, *spatial). The returned
    operator acts on centred, unitary k-space (coils, *grid_shape).
    """
    from bartorch.tools._grappa import spirit_kernel

    return _spirit_consistency(spirit_kernel(calibration, kernel_size, lambda_), grid_shape)
