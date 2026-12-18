"""Normalization of the data before a solve."""

from __future__ import annotations

import torch

from bartorch import _call
from bartorch._operator import as_operand

_estscaling = _call.build("estscaling", __name__)

__all__ = ["data_scaling"]


def data_scaling(
    y: torch.Tensor,
    *,
    A=None,
    percentile: float | None = None,
    compat: bool = False,
    adjoint: torch.Tensor | None = None,
) -> float:
    """Estimate the data normalization factor used in BART reconstructions.

    Data normalization makes regularization weights less dependent on overall
    input intensity.

    Parameters
    ----------
    y : torch.Tensor
        Input data to the solver. For Cartesian encoding, apply the sampling pattern and
        ``fftmod(..., inverse=True)`` first.
    A : LinearOperator, default=None
        Encoding operator.  With one, the estimate is taken from ``|A^H y|``,
        as for a non-Cartesian acquisition; without one, from the k-space
        centre, as BART's ``estscaling`` does.
    percentile : float, default=None
        Percentile of magnitudes used instead of the default BART estimator.
    compat : bool, default=False
        Use the legacy BART median estimator. Requires ``A``.
    adjoint : torch.Tensor, default=None
        Precomputed ``A^H y``, avoiding a redundant adjoint application. Requires ``A``.

    Returns
    -------
    float
        Normalization factor. Returns zero if estimation fails; ``pics`` replaces zero with one.

    Notes
    -----
    Order statistics are computed using ``torch.kthvalue`` on the operator’s device, avoiding the
    full CPU sort used by BART. Both methods return the same order statistics.

    Without ``A`` the estimate is BART's ``estimate_scaling``: the
    root-sum-of-squares image of the fully sampled central region of k-space,
    at most 32 samples along each axis, corrected for the region's size, and the
    90th percentile of its voxel magnitudes -- or their maximum, when the
    maximum exceeds the 90th percentile by at least twice the difference
    between the 90th percentile and the median.  With ``A`` the same rule is
    applied to the magnitudes of ``A^H y``.

    Reconstruction of normalized data produces a normalized image. Multiplication by the
    normalization factor restores the original data scale, as in BART ``pics -S`` and
    :func:`bartorch.apps.pics`.

    ``y``: Without ``A``, use the BART k-space layout with a separate coil dimension because
    normalization is estimated from central k-space.

    Examples
    --------
    >>> from bartorch import optim, tools
    >>> kspace = tools.phantom(32, kspace=True)
    >>> scale = optim.data_scaling(kspace)
    >>> scale > 0
    True
    """
    if A is None:
        estimate = _estscaling(y, **({} if percentile is None else {"percentile": percentile}))
        return float(estimate.reshape(-1)[0].abs())

    if adjoint is None:
        adjoint = A.adjoint(y)
    image = as_operand(adjoint, tuple(adjoint.shape), "the adjoint image")
    magnitudes = image.reshape(-1).abs()
    card = getattr(A, "device", None)
    if card is not None and torch.device(card).type == "cuda" and magnitudes.device.type == "cpu":
        # Selection over tens of millions of values is seconds on the host
        # and milliseconds on the card the operator already uses.
        magnitudes = magnitudes.to(card)
    return _scaling_norm(magnitudes, compat, percentile)


def _scaling_norm(
    magnitudes: torch.Tensor, compat: bool, percentile: float | None, sort: bool | None = None
) -> float:
    """BART's ``estimate_scaling_norm`` over ``magnitudes``, by selection where they lie.

    The same order statistics BART sorts the whole array for -- the median at
    ``n // 2``, the 90th percentile at ``trunc(0.9 n)``, the maximum, or the
    asked-for percentile -- found with ``kthvalue`` on the host and by one
    sort on a card, where selection over tens of millions of values is slow.
    """
    n = magnitudes.numel()
    if n == 0:
        return 0.0
    m = magnitudes.to(torch.float32)
    # On a card one radix sort beats repeated selection; on the host selection wins.
    ordered = torch.sort(m).values if (m.is_cuda if sort is None else sort) else None

    def at(i: int) -> float:
        i = min(n - 1, max(0, i))
        if ordered is not None:
            return float(ordered[i])
        return float(torch.kthvalue(m, i + 1).values)

    if percentile is not None and percentile > 0:
        if percentile > 1:
            raise ValueError(f"the percentile is a fraction, at most one, not {percentile}")
        return at(int(n * percentile))
    median = at(n // 2)
    if compat:
        return median
    p90 = at(int(n * 0.9))
    top = float(m.max() if ordered is None else ordered[-1])
    return p90 if (top - p90) < 2 * (p90 - median) else top
