"""Voxel-wise uncertainty from repeated reconstructions, calibrated to a coverage."""

from __future__ import annotations

import math

import torch

__all__ = ["calibrate", "moments"]


def moments(reconstruct, samples: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance of a randomized reconstruction, voxel by voxel.

    Evaluates ``reconstruct`` repeatedly without autograd, accumulating the
    sample mean and variance online with Welford's algorithm. Memory use is
    independent of the number of repetitions. The variance quantifies
    variability under the chosen randomization (for example, patch-grid shifts,
    dropout, or sampling-mask partitions); it is not a posterior variance or an
    estimate of all sources of reconstruction error. See :func:`calibrate` for
    empirical calibration against reference reconstructions.

    Parameters
    ----------
    reconstruct : callable
        Called with no argument; returns the reconstructed image, complex or
        real, the same shape every time.
    samples : int, default=8
        Number of reconstructions.

    Returns
    -------
    mean, variance : torch.Tensor
        On the device and with the shape of a reconstruction; the variance is
        real, ``E|x - mean|^2`` with the unbiased ``samples - 1`` divisor.

    Examples
    --------
    >>> import torch
    >>> from bartorch import learning
    >>> mean, variance = learning.moments(lambda: 1.0 + 0.1 * torch.randn(16, 16), samples=32)
    >>> mean.shape, variance.shape
    (torch.Size([16, 16]), torch.Size([16, 16]))
    """
    if samples < 2:
        raise ValueError(f"a spread takes at least two reconstructions, not {samples}")
    with torch.no_grad():
        mean = reconstruct().clone()
        squares = torch.zeros(mean.shape, dtype=mean.real.dtype, device=mean.device)
        for count in range(2, samples + 1):
            made = reconstruct()
            delta = made - mean
            mean += delta / count
            squares += (delta.conj() * (made - mean)).real
    return mean, squares / (samples - 1)


def calibrate(error: torch.Tensor, spread: torch.Tensor, coverage: float = 0.9) -> float:
    """Calibrate a scale factor for voxel-wise reconstruction error intervals.

    Computes the conformal-style order statistic of the calibration scores
    ``|error| / spread``: the score of rank ``ceil((n + 1) * coverage)`` from
    smallest to largest. An interval radius is obtained by multiplying the
    spread by this factor. A finite-sample marginal coverage guarantee requires
    exchangeability of the calibration and test scores. Pooling spatially
    correlated voxels or multiple images from the same subject does not
    generally satisfy that assumption, so empirical coverage must be assessed on
    independent held-out data. The procedure does not provide voxel-wise
    conditional coverage.

    Parameters
    ----------
    error : torch.Tensor
        Reconstruction minus reference, over the calibration voxels: every
        voxel of a few held-out subjects, or a mask of them.
    spread : torch.Tensor
        The same voxels' standard deviation, the square root of the variance
        :func:`moments` returns.
    coverage : float, default=0.9
        Target marginal coverage of the error intervals.

    Returns
    -------
    float
        Calibration factor; infinity if the requested rank exceeds the number of
        calibration scores.

    References
    ----------
    Angelopoulos AN, Bates S. Conformal prediction: a gentle introduction.
    Found Trends Mach Learn 2023;16:494-591.

    Examples
    --------
    >>> import torch
    >>> from bartorch import learning
    >>> error = torch.randn(10000)
    >>> round(learning.calibrate(error, torch.ones(10000), coverage=0.9), 1)
    1.6
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"coverage is strictly between 0 and 1, not {coverage}")
    if error.shape != spread.shape:
        raise ValueError(
            f"an error and a spread per voxel: {tuple(error.shape)} and {tuple(spread.shape)}"
        )
    tiny = torch.finfo(torch.float32).tiny
    scores = (error.abs().double() / spread.double().clamp_min(tiny)).reshape(-1)
    n = scores.numel()
    rank = math.ceil((n + 1) * coverage)
    if rank > n:
        return math.inf
    return float(scores.kthvalue(rank).values)
