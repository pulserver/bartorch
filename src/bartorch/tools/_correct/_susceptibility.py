"""Susceptibility distortion correction from a reversed phase-encoding pair, by PyHySCO.

PyHySCO is GPL-3.0-only.  It is an optional extra (``bartorch[pyhysco]``) that
is not distributed with bartorch, and it is imported inside
:func:`correct_susceptibility` when called.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Literal

import torch

__all__ = ["SusceptibilityCorrection", "apply_susceptibility", "correct_susceptibility"]

Optimizer = Literal["gauss-newton", "lbfgs", "admm"]

#: PyHySCO's axis order of a volume, phase encoding last, and its inverse,
#: by phase-encoding axis.
_PERMUTATIONS: dict[int, tuple[list[int], list[int]]] = {
    0: ([2, 1, 0], [2, 1, 0]),
    1: ([2, 0, 1], [1, 2, 0]),
}


@dataclass(frozen=True)
class _SusceptibilityFit:
    field_map: torch.Tensor
    blip_up: torch.Tensor
    blip_down: torch.Tensor


class SusceptibilityCorrection:
    """Displacement calibration from a phase-encode reversed image pair.

    Voxel sizes and displacements share physical units. The displacement
    field is defined on cell edges, one sample longer in the phase-encode
    direction.

    Parameters
    ----------
    blip_up, blip_down : torch.Tensor
        Magnitude images with opposite phase-encode polarity.
    voxel_size : tuple
        Voxel size per image axis in millimetres.
    phase_encoding_axis : int, default=0
        Phase-encoding axis.
    options : dict
        PyHySCO optimizer, regularization and intensity weighting options.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import SusceptibilityCorrection
    >>> correction = SusceptibilityCorrection.from_displacement(
    ...     torch.zeros(9, 8), voxel_size=(1.0, 1.0)
    ... )
    >>> correction.apply(torch.ones(8, 8)).shape
    torch.Size([8, 8])
    """

    def __init__(self, blip_up, blip_down, *, voxel_size, phase_encoding_axis=0, **options):
        fit = correct_susceptibility(
            blip_up,
            blip_down,
            voxel_size=voxel_size,
            phase_encoding_axis=phase_encoding_axis,
            **options,
        )
        self.field_map = fit.field_map
        self.blip_up = fit.blip_up
        self.blip_down = fit.blip_down
        self.voxel_size = tuple(voxel_size)
        self.phase_encoding_axis = phase_encoding_axis
        self.jacobian_weight = _jacobian_weight(
            options.get("jacobian_weight"), options.get("echo_time"), options.get("t2star")
        )

    @classmethod
    def from_displacement(
        cls,
        field,
        *,
        voxel_size,
        phase_encoding_axis=0,
        jacobian_weight=None,
        echo_time=None,
        t2star=None,
    ):
        """Restore a known cell-edge displacement field.

        Parameters
        ----------
        field : torch.Tensor
            Cell-edge displacement map.
        voxel_size : tuple
            Voxel sizes in millimetres.
        phase_encoding_axis : int, default=0
            Phase-encoding axis.
        jacobian_weight : float or None, default=None
            Intensity weight of the displacement derivative.
        echo_time : float or None, default=None
            Echo time for estimating intensity weight.
        t2star : float or None, default=None
            T2* in the same units as echo time.

        Returns
        -------
        SusceptibilityCorrection
            Restored correction.
        """
        obj = cls.__new__(cls)
        obj.field_map = torch.as_tensor(field)
        obj.voxel_size = tuple(voxel_size)
        obj.phase_encoding_axis = phase_encoding_axis
        obj.jacobian_weight = _jacobian_weight(jacobian_weight, echo_time, t2star)
        return obj

    def apply(
        self, image, *, blip="up", order=3, jacobian_weight=None, echo_time=None, t2star=None
    ):
        """Correct an image with this displacement and Jacobian weighting.

        Parameters
        ----------
        image : torch.Tensor
            Image on the displacement grid.
        blip : str, default='up'
            Phase encoding polarity, up or down.
        order : int, default=3
            Interpolation order.
        jacobian_weight : float or None, default=None
            Intensity weight of the displacement derivative.
        echo_time : float or None, default=None
            Echo time for estimating intensity weight.
        t2star : float or None, default=None
            T2* in the same units as echo time.

        Returns
        -------
        torch.Tensor
            Distortion-corrected image.
        """
        weight = (
            self.jacobian_weight
            if jacobian_weight is None and echo_time is None and t2star is None
            else _jacobian_weight(jacobian_weight, echo_time, t2star)
        )
        return apply_susceptibility(
            image,
            self.field_map,
            voxel_size=self.voxel_size,
            phase_encoding_axis=self.phase_encoding_axis,
            blip=blip,
            jacobian_weight=weight,
            order=order,
        )


def _require_pyhysco() -> dict[str, Any]:
    try:
        from EPI_MRI.EPIMRIDistortionCorrection import (
            DataObject,
            EPIMRIDistortionCorrection,
        )
        from EPI_MRI.ImageModels import Interp1D
        from EPI_MRI.LinearOperators import myLaplacian3D
        from EPI_MRI.utils import m_plus
        from optimization.ADMM import ADMM
        from optimization.GaussNewton import GaussNewton
        from optimization.LBFGS import LBFGS
    except ImportError as error:
        raise ImportError(
            "susceptibility correction needs PyHySCO, which is GPL-3.0-only and not "
            "distributed with bartorch: pip install 'bartorch[pyhysco]'"
        ) from error
    return {
        "DataObject": DataObject,
        "correction": EPIMRIDistortionCorrection,
        "Interp1D": Interp1D,
        "laplacian": myLaplacian3D,
        "m_plus": m_plus,
        "optimizers": {"gauss-newton": GaussNewton, "lbfgs": LBFGS, "admm": ADMM},
    }


def _domain(
    shape: tuple[int, ...],
    voxel_size: tuple[float, ...],
    permutation: list[int],
    *,
    dtype: torch.dtype,
    device: torch.device,
):
    """PyHySCO's image domain ``omega``, cell counts ``m`` and cell size ``h``."""
    extent = torch.zeros(2 * len(shape), dtype=dtype, device=device)
    extent[1::2] = torch.tensor(
        [size * count for size, count in zip(voxel_size, shape, strict=True)],
        dtype=dtype,
        device=device,
    )
    omega = torch.zeros_like(extent)
    for axis, source in enumerate(permutation):
        omega[2 * axis : 2 * axis + 2] = extent[2 * source : 2 * source + 2]
    counts = torch.tensor(shape, dtype=torch.int, device=device)[permutation]
    spacing = (omega[1::2] - omega[:-1:2]) / counts
    return omega, counts, spacing


def _data_object(
    blip_up: torch.Tensor,
    blip_down: torch.Tensor,
    voxel_size: tuple[float, ...],
    permutation: list[int],
    inverse: list[int],
    parts: dict[str, Any],
    *,
    dtype: torch.dtype,
    device: torch.device,
):
    """PyHySCO's ``DataObject`` populated from tensors.

    ``DataObject.__init__`` loads NIfTI files by path, so the object is created
    without it and given the attributes that constructor sets.
    """
    holder = parts["DataObject"].__new__(parts["DataObject"])
    holder.device = device
    holder.dtype = dtype
    holder.omega, holder.m, holder.h = _domain(
        tuple(blip_up.shape), voxel_size, permutation, dtype=dtype, device=device
    )
    holder.p = inverse
    up = blip_up.to(device=device, dtype=dtype).permute(permutation)
    down = blip_down.to(device=device, dtype=dtype).permute(permutation)
    holder.im1, holder.im2 = up, down
    holder.intensity_offset = torch.minimum(up.min(), down.min())
    holder.intensity_scale = _intensity_scale(up, down, holder.intensity_offset)
    normalised_up = (up - holder.intensity_offset) / holder.intensity_scale
    normalised_down = (down - holder.intensity_offset) / holder.intensity_scale
    holder.I1 = parts["Interp1D"](normalised_up, holder.omega, holder.m, dtype=dtype, device=device)
    holder.I2 = parts["Interp1D"](
        normalised_down, holder.omega, holder.m, dtype=dtype, device=device
    )
    return holder


#: Quantile of the pair's intensities that PyHySCO's data term sees as 256.
INTENSITY_QUANTILE = 0.99


def _intensity_scale(up: torch.Tensor, down: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Return the intensity per unit of PyHySCO's ``[0, 256]`` scale.

    The weight of the smoothness penalty is relative to the data term, which
    grows with the square of the image intensity; the pair's
    ``INTENSITY_QUANTILE`` maps to 256, so a few bright voxels, such as
    vessels or fat, do not set that weight.
    """
    values = torch.cat([up.reshape(-1), down.reshape(-1)]) - offset
    if values.numel() > 2**24:
        values = values[:: values.numel() // 2**24 + 1]
    level = torch.quantile(values, INTENSITY_QUANTILE)
    if level <= 0:
        level = values.max()
    return torch.clamp(level, min=torch.finfo(values.dtype).tiny) / 256


def correct_susceptibility(
    blip_up: torch.Tensor,
    blip_down: torch.Tensor,
    *,
    voxel_size: tuple[float, ...],
    phase_encoding_axis: int = 0,
    alpha: float = 300.0,
    beta: float = 1e-4,
    optimizer: Optimizer = "gauss-newton",
    max_iter: int = 10,
    device: torch.device | str | None = None,
    prealign: bool = False,
    jacobian_weight: float | None = None,
    echo_time: float | None = None,
    t2star: float | None = None,
) -> _SusceptibilityFit:
    """Correct susceptibility distortion from a pair with reversed phase encoding.

    The displacement field is PyHySCO's estimate [1]_: the field that brings
    the two images, displaced in opposite directions along the phase-encoding
    axis, into register, under a smoothness penalty and an invertibility
    constraint.  The computation stays in memory and on tensors; nothing is
    read from or written to disk.

    Parameters
    ----------
    blip_up, blip_down : torch.Tensor
        Real images of one shape, 2D or 3D, with opposite phase-encoding
        polarity. A 2D pair is corrected in its plane only.
    voxel_size : tuple of float
        Voxel size per axis of the images, in millimetres.
    phase_encoding_axis : int, default=0
        Phase-encoding axis: one of the first two axes of the images.
    alpha : float, default=300.0
        Weight of the smoothness penalty on the field, against a data term
        in which the pair's ``INTENSITY_QUANTILE`` intensity is 256.
    beta : float, default=0.0001
        Weight of the invertibility constraint.
    optimizer : {"gauss-newton", "lbfgs", "admm"}, default='gauss-newton'
        PyHySCO optimizer.
    max_iter : int, default=10
        Optimizer iterations.
    device : torch.device or str, default=None
        Device of the computation, which runs in float64; that of ``blip_up``
        if ``None``.
    prealign : bool, default=False
        Remove a uniform displacement by cross-correlating the pair's profiles
        before PyHySCO; off by default.
    jacobian_weight : float, default=None
        Weight :math:`\\kappa` of the displacement's derivative in the intensity
        model; 1 is mass-preserving.
    echo_time, t2star : float, default=None
        Echo time of the pair and a T2* of the tissue, in one unit; given
        together, and without ``jacobian_weight``, they set
        :math:`\\kappa = 1 - TE / T_2^*`, clipped to
        ``[JACOBIAN_WEIGHT_FLOOR, 1]``.

    Returns
    -------
    SusceptibilityCorrection
        The displacement field and the corrected pair.

    Raises
    ------
    ImportError
        If PyHySCO is not installed.
    ValueError
        If the images differ in shape, ``voxel_size`` does not give one value
        per axis, the phase-encoding axis is not one of the first two, the
        optimizer is unknown, ``jacobian_weight`` is outside ``(0, 1]``, only
        one of ``echo_time`` and ``t2star`` is given, or they are given with
        ``jacobian_weight``.

    Notes
    -----
    ``prealign``: For a uniform off-resonance many voxels wide, such as a centre
    frequency far off the sample's resonance at a low phase-encode bandwidth per
    voxel, which PyHySCO cannot recover from zero. Off by default: the profiles are
    summed over the whole image, so anything displaced otherwise than the tissue of
    interest, such as fat moved the other way or signal wrapped across the field of
    view, draws the lag and puts its constant into the field (a 7T head pair with
    fat: about 2 voxels, -90 Hz, against a true median of -16 Hz). The removed
    displacement is part of the returned ``field_map``.

    ``jacobian_weight``: Along an echo-planar train a field gradient also moves the
    echo, by :math:`TE\\,\\partial b / \\partial x`, in opposite directions in the
    two images, so T2* decay weakens their intensity contrast to :math:`(1 +
    \\partial b)\\,e^{-TE\\,\\partial b / T_2^*} \\approx 1 + (1 - TE /
    T_2^*)\\,\\partial b`, which PyHySCO, fitting the full Jacobian, answers with a
    field too small. In ``(0, 1]``; ``None`` is 1 unless ``echo_time`` and
    ``t2star`` give it.

    References
    ----------
    .. [1] Julian A, Ruthotto L. PyHySCO: GPU-enabled susceptibility artifact
       distortion correction in seconds. Front Neurosci 2024.

    Examples
    --------
    Needs PyHySCO; ``up`` and ``down`` are the blip-up and blip-down images:

    >>> from bartorch import tools
    >>> result = correct_susceptibility(up, down, voxel_size=(1, 1, 1))  # doctest: +SKIP
    >>> result.field_map.shape  # doctest: +SKIP
    """
    if blip_up.shape != blip_down.shape:
        raise ValueError(
            f"the pair must have one shape, got {tuple(blip_up.shape)} and {tuple(blip_down.shape)}"
        )
    if len(voxel_size) != blip_up.ndim:
        raise ValueError(f"voxel_size has {len(voxel_size)} entries for a {blip_up.ndim}D image")
    if blip_up.ndim not in (2, 3) or phase_encoding_axis % blip_up.ndim not in _PERMUTATIONS:
        raise ValueError(
            f"no PyHySCO axis order for a {blip_up.ndim}D image with phase encoding along "
            f"axis {phase_encoding_axis}; images are 2D or 3D and the axis is 0 or 1"
        )
    if optimizer not in ("gauss-newton", "lbfgs", "admm"):
        raise ValueError(f"unknown optimizer {optimizer!r}")
    kappa = _jacobian_weight(jacobian_weight, echo_time, t2star)
    if blip_up.ndim == 2:
        return _corrected_slice(
            blip_up,
            blip_down,
            voxel_size=tuple(voxel_size),
            phase_encoding_axis=phase_encoding_axis,
            alpha=alpha,
            beta=beta,
            optimizer=optimizer,
            max_iter=max_iter,
            device=device,
            prealign=prealign,
            jacobian_weight=kappa,
        )
    permutation, inverse = _PERMUTATIONS[phase_encoding_axis % blip_up.ndim]
    parts = _require_pyhysco()
    resolved = torch.device(device) if device is not None else blip_up.device

    axis = phase_encoding_axis % blip_up.ndim
    offset = 0.0
    if prealign:
        # The blip-down image is the blip-up one moved by ``lag`` voxels; the
        # undistorted object lies half-way, at x + offset in the blip-up
        # image and x - offset in the blip-down one.
        # Whole voxels only: a roll does not blur, and PyHySCO takes the
        # remaining half voxel at most.
        offset = -float(round(0.5 * _profile_lag(blip_up, blip_down, axis)))
        blip_up = _sampled(blip_up, offset, axis)
        blip_down = _sampled(blip_down, -offset, axis)

    holder = _data_object(
        blip_up,
        blip_down,
        tuple(voxel_size),
        permutation,
        inverse,
        parts,
        dtype=torch.float64,
        device=resolved,
    )
    objective = parts["correction"](holder, alpha, beta, regularizer=parts["laplacian"])
    if kappa != 1.0:
        # PyHySCO forms the Jacobian, its derivative and the Hessian's
        # intensity terms all from this one difference operator, so scaling
        # its kernel scales the Jacobian's weight consistently everywhere.
        objective.D = copy.copy(objective.D)
        objective.D.kernel = objective.D.kernel * kappa
    initial = objective.initialize(blur_result=True)

    solver = parts["optimizers"][optimizer](objective, max_iter=max_iter, verbose=False, path=None)
    # PyHySCO writes an iteration log file unless pointed elsewhere.
    solver.log.log_file = os.devnull
    solver.run_correction(initial)

    field = solver.Bc.detach()
    shape = list(holder.m)
    up, down = _in_input_units(objective, holder, field)
    return _SusceptibilityFit(
        field_map=field.reshape(list(parts["m_plus"](holder.m))).permute(holder.p)
        + offset * float(voxel_size[axis]),
        blip_up=up.reshape(shape).permute(holder.p),
        blip_down=down.reshape(shape).permute(holder.p),
    )


#: Smallest Jacobian weight ``echo_time`` and ``t2star`` give: below it the
#: pair carries almost no intensity contrast for PyHySCO to fit.
JACOBIAN_WEIGHT_FLOOR = 0.1


def _jacobian_weight(weight: float | None, echo_time: float | None, t2star: float | None) -> float:
    """Return the Jacobian weight :func:`correct_susceptibility` fits with."""
    if (echo_time is None) != (t2star is None):
        raise ValueError("echo_time and t2star are given together")
    if echo_time is not None:
        if weight is not None:
            raise ValueError("give jacobian_weight or echo_time and t2star, not both")
        if not (echo_time >= 0 and t2star > 0):
            raise ValueError(f"echo_time >= 0 and t2star > 0, got {echo_time} and {t2star}")
        return min(1.0, max(JACOBIAN_WEIGHT_FLOOR, 1.0 - echo_time / t2star))
    if weight is None:
        return 1.0
    if not 0.0 < weight <= 1.0:
        raise ValueError(f"jacobian_weight is in (0, 1], got {weight}")
    return float(weight)


#: Thickness, in in-plane voxels, of the planes a slice is stacked into.
_SLICE_DEPTH = 100.0


def _corrected_slice(blip_up, blip_down, *, voxel_size, phase_encoding_axis, **options):
    """:func:`correct_susceptibility` of a 2D pair, by PyHySCO's three-dimensional model.

    The slice is repeated in three planes thick enough that the smoothness
    penalty across them, and at the stack's ends, which pulls the field
    towards zero, is negligible against that within the slice.
    """
    depth = _SLICE_DEPTH * max(voxel_size)
    result = correct_susceptibility(
        blip_up.unsqueeze(-1).expand(*blip_up.shape, 3),
        blip_down.unsqueeze(-1).expand(*blip_down.shape, 3),
        voxel_size=(*voxel_size, depth),
        phase_encoding_axis=phase_encoding_axis,
        **options,
    )
    return _SusceptibilityFit(
        field_map=result.field_map[..., 1].contiguous(),
        blip_up=result.blip_up[..., 1].contiguous(),
        blip_down=result.blip_down[..., 1].contiguous(),
    )


def apply_susceptibility(
    image: torch.Tensor,
    field_map: torch.Tensor,
    *,
    voxel_size: tuple[float, ...],
    phase_encoding_axis: int = 0,
    blip: Literal["up", "down"] = "up",
    jacobian_weight: float | None = None,
    echo_time: float | None = None,
    t2star: float | None = None,
    order: int = 3,
) -> torch.Tensor:
    """Correct an image for susceptibility distortion with a known displacement field.

    The model is that of :func:`correct_susceptibility`: the blip-up image is
    sampled at :math:`x + b(x)` and its intensity multiplied by
    :math:`1 + \\partial b / \\partial x`, the blip-down image at
    :math:`x - b(x)` with :math:`1 - \\partial b / \\partial x`.  The field,
    estimated once from a pair, so corrects every later image acquired with
    the same phase encoding and field, as FSL's ``applytopup --method=jac``
    does.  The image is interpolated along the phase-encoding axis with the
    kernels of :func:`~bartorch.tools.warp`, Keys cubic by default, wrapping
    around the field of view as the phase encoding does; the interpolation
    runs in torch, on the image's device and in its precision.  Half a voxel
    off the grid, at half the highest phase-encoding frequency, linear
    interpolation keeps 0.71 of the amplitude and the cubic kernel 0.88.
    Nothing but torch is needed.

    An image read at the echo time of a gradient-echo pair whose field was
    fitted with a ``jacobian_weight`` (or ``echo_time`` and ``t2star``) below
    1 piles up only :math:`1 + \\kappa\\,\\partial b / \\partial x` of the
    displaced signal: the same weight here multiplies its intensity by that
    instead of the full Jacobian.

    Parameters
    ----------
    image : torch.Tensor
        Real or complex image, 2D or 3D.
    field_map : torch.Tensor
        Displacement along the phase-encoding axis in ``voxel_size`` units, on
        cell edges, as ``SusceptibilityCorrection.field_map``.
    voxel_size : tuple of float
        Voxel size per axis of the image, in the units of ``field_map``.
    phase_encoding_axis : int, default=0
        Phase-encoding axis of ``image`` and ``field_map``.
    blip : {"up", "down"}, default='up'
        Phase-encoding polarity of ``image``: ``"up"`` for the image passed as
        ``blip_up`` to :func:`correct_susceptibility`.
    jacobian_weight : float | None, default=None
        Weight :math:`\\kappa` in :math:`(0, 1]` of the intensity term, as in
        :func:`correct_susceptibility`; ``None`` is 1, the full Jacobian.
    echo_time, t2star : float, default=None
        Given together instead of ``jacobian_weight``: :math:`\\kappa = 1 -`
        ``echo_time / t2star``, clipped to ``[JACOBIAN_WEIGHT_FLOOR, 1]``.
    order : {0, 1, 3}, default=3
        Interpolation along the phase-encoding axis: nearest neighbour,
        linear, or Keys cubic (:math:`a = -1/2`), the kernels of
        :func:`~bartorch.tools.warp`.

    Returns
    -------
    torch.Tensor
        The corrected image, of the shape of ``image``.

    Raises
    ------
    ValueError
        If ``field_map`` is not one sample longer than ``image`` along the
        phase-encoding axis and of its size along the others, ``voxel_size``
        does not give one value per axis, ``blip`` or ``order`` is unknown,
        or the Jacobian weight options are out of range or combined wrongly.

    Examples
    --------
    A uniform displacement of three voxels along the phase-encoding axis, as the
    field map on cell edges carries it:

    >>> import torch
    >>> from bartorch import tools
    >>> image = torch.rand(32, 12, dtype=torch.float64)
    >>> field = torch.full((33, 12), 3.0 * 2.0, dtype=torch.float64)
    >>> up = apply_susceptibility(image, field, voxel_size=(2.0, 1.0))
    >>> torch.allclose(up, torch.roll(image, -3, dims=0))
    True
    """
    kappa = _jacobian_weight(jacobian_weight, echo_time, t2star)
    if blip not in ("up", "down"):
        raise ValueError(f"blip is 'up' or 'down', got {blip!r}")
    if len(voxel_size) != image.ndim:
        raise ValueError(f"voxel_size has {len(voxel_size)} entries for a {image.ndim}D image")
    axis = phase_encoding_axis % image.ndim
    expected = list(image.shape)
    expected[axis] += 1
    if list(field_map.shape) != expected:
        raise ValueError(
            f"the field of a {tuple(image.shape)} image along axis {axis} is "
            f"{tuple(expected)}, got {tuple(field_map.shape)}"
        )
    if order not in _ORDERS:
        raise ValueError(f"order is one of {_ORDERS}, got {order!r}")
    sign = 1.0 if blip == "up" else -1.0
    dtype = torch.promote_types(field_map.dtype, torch.float32)
    edges = field_map.to(device=image.device, dtype=dtype) / float(voxel_size[axis])
    count = image.shape[axis]
    along = [1] * image.ndim
    along[axis] = count
    # Cell-centred displacement and its derivative, in voxels.
    low, high = edges.narrow(axis, 0, count), edges.narrow(axis, 1, count)
    position = torch.arange(count, device=image.device, dtype=dtype).view(along) + sign * 0.5 * (
        low + high
    )
    jacobian = 1.0 + sign * kappa * (high - low)
    image = image.to(torch.promote_types(image.dtype, dtype))
    return _resampled(image, position, axis, order) * jacobian


#: Interpolation orders: nearest neighbour, linear and Keys cubic.
_ORDERS = (0, 1, 3)


def _keys(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Keys' cubic convolution weights, at :math:`a = -1/2`, of the neighbours ``-1, 0, 1, 2``.

    ``t`` in ``[0, 1)`` is the position past neighbour 0.  These are BART's
    ``spline_keys`` (``motion/interpolate.c``), the kernel of
    :func:`~bartorch.tools.warp` at order 3, expanded in powers of ``t``.
    """
    square = t * t
    return (
        t * (t * (-0.5 * t + 1.0) - 0.5),
        square * (1.5 * t - 2.5) + 1.0,
        t * (t * (-1.5 * t + 2.0) + 0.5),
        square * (0.5 * t - 0.5),
    )


def _resampled(image: torch.Tensor, position: torch.Tensor, axis: int, order: int) -> torch.Tensor:
    """Return ``image`` sampled at ``position`` voxels along ``axis``, circularly.

    One gather per neighbour over the whole image, weighted and summed on the
    image's device: nearest takes the voxel ``floor(x + 1/2)``, as BART's
    ``spline_nn`` does; linear weighs two neighbours and cubic four.
    """
    count = image.shape[axis]
    if order == 0:
        return image.gather(axis, torch.floor(position + 0.5).to(torch.long) % count)
    left = torch.floor(position)
    t = position - left
    weights = _keys(t) if order == 3 else (1.0 - t, t)
    # The image with the neighbours each end needs, so that one index serves
    # every neighbour: neighbour k of voxel i is ``left[i] + k`` in it.
    before = 1 if order == 3 else 0
    index = torch.arange(-before, count + len(weights) - 1 - before, device=image.device) % count
    padded = image.index_select(axis, index)
    index = left.to(torch.long) % count
    out = None
    for weight in weights:
        sample = padded.gather(axis, index)
        if image.is_complex():
            sample, weight = torch.view_as_real(sample), weight.unsqueeze(-1)
        out = sample * weight if out is None else out.addcmul_(sample, weight)
        index += 1
    return torch.view_as_complex(out) if image.is_complex() else out


def _in_input_units(objective, holder, field: torch.Tensor):
    """The corrected pair at ``field``, in the intensity units of the input pair.

    PyHySCO corrects the pair after mapping its joint range onto ``[0, 256]``;
    the correction is linear in the image, so the map is undone with the
    offset carried through each image's own intensity modulation.
    """
    with torch.no_grad():
        objective.eval(field)
        jacobian = objective.D.mat_mul(field)
    return (
        objective.corr1 * holder.intensity_scale + holder.intensity_offset * (1 + jacobian),
        objective.corr2 * holder.intensity_scale + holder.intensity_offset * (1 - jacobian),
    )


def _profile_lag(blip_up: torch.Tensor, blip_down: torch.Tensor, axis: int) -> float:
    """Return the lag, in voxels, by which ``blip_down`` is ``blip_up`` moved along ``axis``.

    The magnitude profiles along ``axis`` (summed over the other axes) are
    cross-correlated circularly, and the peak is refined to a fraction of a
    voxel by a parabola through it and its neighbours.
    """
    others = [d for d in range(blip_up.ndim) if d != axis]
    up = blip_up.abs().to(torch.float64)
    down = blip_down.abs().to(torch.float64)
    a = up.sum(dim=others) if others else up
    b = down.sum(dim=others) if others else down
    a, b = a - a.mean(), b - b.mean()
    n = a.numel()
    xc = torch.fft.irfft(torch.conj(torch.fft.rfft(a)) * torch.fft.rfft(b), n=n)
    k = int(torch.argmax(xc))
    before, peak, after = float(xc[(k - 1) % n]), float(xc[k]), float(xc[(k + 1) % n])
    curvature = before - 2.0 * peak + after
    lag = k + (0.5 * (before - after) / curvature if curvature < 0 else 0.0)
    return lag - n if lag > n / 2 else lag


def _sampled(image: torch.Tensor, offset: float, axis: int) -> torch.Tensor:
    """Return ``image`` sampled at ``x + offset`` voxels along ``axis``: linear, circular."""
    whole = int(torch.floor(torch.tensor(offset)))
    fraction = offset - whole
    return (1.0 - fraction) * torch.roll(image, -whole, dims=axis) + fraction * torch.roll(
        image, -(whole + 1), dims=axis
    )
