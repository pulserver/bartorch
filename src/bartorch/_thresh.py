"""Thresholding."""

from __future__ import annotations

import torch

from bartorch._call import curated
from bartorch._dispatch import dispatch
from bartorch._operator import axes_flags

__all__ = ["hard_thresh", "soft_thresh"]


@curated("threshold")
def soft_thresh(
    lamda: float, input: torch.Tensor, *, joint_axes: int | tuple[int, ...] = ()
) -> torch.Tensor:
    """Soft thresholding, ``x * max(1 - lamda / |x|, 0)``.

    BART's ``threshold``, with ``-j`` for ``joint_axes``.

    Parameters
    ----------
    lamda : float
        Threshold, in the units of ``input``'s magnitude.
    input : torch.Tensor
        Array to threshold.
    joint_axes : int or tuple of int, default=()
        Axes over which ``|x|`` is the Euclidean norm, so that each fibre
        along them is shrunk as one vector; empty for element-wise.

    Returns
    -------
    torch.Tensor
        The shape of ``input``.

    Examples
    --------
    >>> import torch, bartorch
    >>> x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.complex64)
    >>> bartorch.soft_thresh(1.0, x).real
    tensor([ 0., -1.,  2.])
    """
    joint = joint_axes if isinstance(joint_axes, int) else tuple(joint_axes)
    flags = axes_flags(joint, input.ndim) if joint != () else None
    return dispatch("threshold", [input], None, _pos=[float(lamda)], j=flags).reshape(input.shape)


@curated("threshold")
def hard_thresh(lamda: float, input: torch.Tensor) -> torch.Tensor:
    """Hard thresholding: keep ``x`` where ``|x| > lamda``, zero elsewhere.

    BART's ``threshold -H``.

    Parameters
    ----------
    lamda : float
        Threshold, in the units of ``input``'s magnitude.
    input : torch.Tensor
        Array to threshold.

    Returns
    -------
    torch.Tensor
        The shape of ``input``.

    Examples
    --------
    >>> import torch, bartorch
    >>> x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.complex64)
    >>> bartorch.hard_thresh(1.0, x).real
    tensor([ 0., -2.,  3.])
    """
    return dispatch("threshold", [input], None, _pos=[float(lamda)], H=True).reshape(input.shape)
