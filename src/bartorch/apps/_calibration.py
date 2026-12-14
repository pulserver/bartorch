"""Coil sensitivity maps fitted by ``nlinv`` to the centre of k-space."""

from __future__ import annotations

import math

import numpy as np
import scipy.spatial
import torch

import bartorch
from bartorch import _cuda, tools
from bartorch._dispatch import dispatch

__all__ = ["nlinv_maps"]


def _normalized(maps: torch.Tensor) -> torch.Tensor:
    return maps / maps.abs().square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)


def _centre(n: int, m: int) -> slice:
    """The ``m`` points of an axis of ``n`` whose centre, ``m // 2``, is the axis's, ``n // 2``."""
    return slice(n // 2 - m // 2, n // 2 - m // 2 + m)


#: ``a`` of BART's Sobolev weighting ``(1 + a |k / n|^2)^(-b/2)`` of the
#: sensitivities, ``k / n`` the frequency relative to the grid they are on.
SOBOLEV_A = 220.0


def _upsampled(maps: torch.Tensor, shape: tuple[int, ...], normalize: bool = True) -> torch.Tensor:
    """``(coils, *grid)`` maps zero-filled in k-space to ``(coils, *shape)``.

    Normalized to unit root sum of squares over the coils if ``normalize``.
    """
    axes = tuple(-i for i in range(1, len(shape) + 1) if shape[-i] > 1)
    centre = (slice(None), *(_centre(n, m) for n, m in zip(shape, maps.shape[1:])))
    spectrum = maps.new_zeros((maps.shape[0], *shape))
    spectrum[centre] = bartorch.fft(maps, axes)
    maps = bartorch.fft(spectrum, axes, inverse=True)
    return _normalized(maps) if normalize else maps


def _on_device(kspace: torch.Tensor, options: dict) -> dict:
    """``options`` with BART's GPU fit (``nlinv -g``) for k-space on a CUDA device BART runs on."""
    if kspace.device.type == "cuda" and _cuda.available():
        return {**options, "g": True}
    return options


def _scaled_sobolev(grid: list[int], shape: tuple[int, ...], options: dict) -> dict:
    """``options`` with the Sobolev ``a`` scaled from ``shape`` to the smaller ``grid``.

    By the square of the ratio of the two along the shortest cropped axis, so
    that the weighting is, there, the one ``shape`` gives.
    """
    cropped = [m / n for n, m in zip(shape, grid) if m < n]
    if not cropped:
        return options
    return {"alpha": SOBOLEV_A * max(cropped) ** 2, **options}


def _cartesian_maps(
    volume: torch.Tensor, size: int, normalize: bool = True, **options
) -> torch.Tensor:
    """Sensitivities of ``(coils, z, y, x)`` k-space, fitted to its central ``size`` lines.

    ``nlinv`` runs on the grid of the central lines alone, and the maps are
    brought to the grid of ``volume`` by zero-filling their k-space.
    """
    if volume.shape[0] == 1:
        return torch.ones_like(volume)
    shape = tuple(volume.shape[1:])
    grid = [min(size, n) for n in shape]
    centre = (slice(None), *(_centre(n, m) for n, m in zip(shape, grid)))
    low = volume[centre].contiguous()
    options = _on_device(volume, _scaled_sobolev(grid, shape, options))
    _, maps = tools.nlinv(low, maps=1, return_sensitivities=True, **options)
    return _upsampled(maps.reshape(low.shape).to(volume.device), shape, normalize)


#: Calibration region, in lines of every axis, of the ESPIRiT eigenvalue map a crop is drawn from.
CROP_CALIBRATION = 24

#: Lines of every axis of the grid the eigenvalue map is computed on; the
#: support is a hull, so its boundary needs no finer grid.
CROP_GRID = 48

#: ESPIRiT kernel width, in lines, of a plane and of a volume (whose
#: calibration matrix, ``kernel**3 * coils`` columns wide, the eigensolver
#: works through), and the narrowest kernel a thin axis may take.
CROP_KERNEL = 6
CROP_KERNEL_VOLUME = 4
CROP_KERNEL_MIN = 3


def _convex_hull(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The voxels of a ``shape`` grid inside the convex hull of the true voxels of ``mask``.

    ``mask`` samples the same field of view as ``shape`` on a coarser grid,
    centred on the same voxel (``n // 2``); axes of one point repeat. A
    region with no extent along some axis gives the whole grid. Facets
    within one voxel of each other are merged (Qhull ``C-1``), which keeps
    their count, and the cost of the test, independent of the voxelized
    boundary's steps.
    """
    axes = [axis for axis, n in enumerate(mask.shape) if n > 1]
    scale = np.array([shape[axis] / mask.shape[axis] for axis in axes])
    low = np.array([mask.shape[axis] // 2 for axis in axes])
    high = np.array([shape[axis] // 2 for axis in axes])
    points = (np.argwhere(mask)[:, axes] - low) * scale + high
    if len(points) <= len(axes):
        return np.ones(shape, dtype=bool)
    try:
        hull = scipy.spatial.ConvexHull(points, qhull_options="C-1")
    except scipy.spatial.QhullError:
        return np.ones(shape, dtype=bool)
    coordinates = [
        np.arange(shape[axis], dtype=np.float32).reshape(
            [shape[axis] if a == axis else 1 for a in range(len(shape))]
        )
        for axis in axes
    ]
    tolerance = 0.5 * float(scale.max())
    inside = np.ones([shape[axis] if axis in axes else 1 for axis in range(len(shape))], bool)
    for *normal, offset in hull.equations:
        distance = sum(n * c for n, c in zip(normal, coordinates)) + offset
        inside &= distance <= tolerance
    return np.broadcast_to(inside, shape)


def _support(volume: torch.Tensor, size: int, crop: float, margin: int) -> torch.Tensor:
    """Hull of where the ESPIRiT eigenvalue of ``(coils, z, y, x)`` k-space exceeds ``crop``.

    The eigenvalue map comes from the central ``min(size, CROP_CALIBRATION)``
    lines (``ecalib``), on the grid of the central ``CROP_GRID`` lines. Near
    air-tissue interfaces the eigenvalue drops below ``crop`` inside the head
    and splits the region in pieces; maps cut there send the signal they
    cannot hold to the other aliases of a SENSE or simultaneous-multislice
    unfolding, so the region is closed to its convex hull on the grid of
    ``volume``, then grown by a ball of ``margin`` voxels (``morphop -d -B``).

    The eigenvalues are only meaningful when every axis of the calibration
    region holds at least ``2 k + 1`` lines for a kernel of ``k`` lines, so
    the kernel narrows on a thin axis; an axis too thin even for
    ``CROP_KERNEL_MIN`` is calibrated from its k = 0 line, the projection of
    the object along it, and the support repeats along that axis. Returns a
    real ``(1, z, y, x)`` mask of zeros and ones.
    """
    shape = tuple(volume.shape[1:])
    thin = [axis for axis, n in enumerate(shape, 1) if 1 < n < 2 * CROP_KERNEL_MIN + 1]
    for axis in thin:
        volume = volume.narrow(axis, shape[axis - 1] // 2, 1)
    grid = [min(CROP_GRID, n) for n in volume.shape[1:]]
    volume = volume[(slice(None), *(_centre(n, m) for n, m in zip(volume.shape[1:], grid)))]
    encoded = [n for n in grid if n > 1]
    calib = min(size, CROP_CALIBRATION, *encoded)
    kernel = CROP_KERNEL if len(encoded) < 3 else CROP_KERNEL_VOLUME
    _, eig = tools.ecalib(
        volume.contiguous(),
        maps=1,
        calib_size=calib,
        kernel_size=min(kernel, (calib - 1) // 2),
        return_eigenvalues=True,
    )
    region = (eig.reshape(grid).abs() > crop).cpu().numpy()
    hull = torch.from_numpy(np.array(_convex_hull(region, shape)))
    mask = hull.to(torch.complex64)[None].contiguous()
    if margin > 0:
        mask = dispatch("morphop", [mask[0]], [0, 1, 2], _pos=[2 * margin + 1], d=True, B=True)[
            None
        ]
    return mask.real.to(volume.device)


def _radial_maps(
    kspace: torch.Tensor,
    traj: torch.Tensor,
    radius: float,
    shape: tuple[int, ...] | None,
    normalize: bool = True,
    **options,
) -> torch.Tensor:
    """Sensitivities of non-Cartesian k-space, fitted to the samples within ``radius``.

    ``nlinv -t`` runs on those samples alone, on a grid of ``2 ceil(radius)``
    points an axis, and the maps are brought to ``shape``, by default the
    grid BART estimates from the whole trajectory, by zero-filling their
    k-space.
    """
    if shape is None:
        x, y, z = (int(n) for n in tools.estdims(traj.real.cpu()).split())
        shape = (y, x) if z == 1 else (z, y, x)
    shape = tuple(shape)
    if kspace.shape[0] == 1:
        return torch.ones((1, *shape), dtype=kspace.dtype, device=kspace.device)
    grid = [min(2 * math.ceil(radius), n) for n in shape]
    centre = traj.real.square().sum(dim=-1).sqrt() <= radius
    samples = kspace[:, centre][:, None, :, None]
    options = _on_device(kspace, _scaled_sobolev(grid, shape, options))
    _, maps = tools.nlinv(
        samples,
        traj=traj[centre][None],
        maps=1,
        return_sensitivities=True,
        x=(*grid[::-1], 1)[:3],
        **options,
    )
    return _upsampled(maps.reshape(kspace.shape[0], *grid).to(kspace.device), shape, normalize)


def nlinv_maps(
    kspace: torch.Tensor,
    traj: torch.Tensor | None = None,
    *,
    size: int = 24,
    radius: float = 12.0,
    shape: tuple[int, ...] | None = None,
    phase_pole: int | None = None,
    sobolev: float | None = None,
    crop: float | None = None,
    margin: int = 0,
    normalize: bool = True,
) -> torch.Tensor:
    """Coil sensitivity maps fitted to the low-resolution centre of k-space.

    One set of maps from ``bart nlinv -m 1``, normalized to unit root sum of
    squares over the coils (unit sensitivity for one coil) unless
    ``normalize`` is false. The maps are
    fitted on a grid of the low-resolution centre alone, with the Sobolev
    weighting of the sensitivities scaled to that grid, and zero-filled in
    k-space to the image grid.

    Parameters
    ----------
    kspace : torch.Tensor
        Complex k-space. Cartesian: ``(coils, [z,] y, x)`` on the
        reconstruction grid. Non-Cartesian: ``(coils, shots, samples)``.
    traj : torch.Tensor, default=None
        Trajectory ``(shots, samples, 3)`` in units of the image grid; ``None``
        for Cartesian data. Its kz may be nonzero.
    size : int, default=24
        Cartesian: lines of every encoded axis, around the centre, the maps
        are fitted to.
    radius : float, default=12.0
        Non-Cartesian: distance from the k-space centre, in grid units, within
        which samples are fitted, on a grid of ``2 ceil(radius)`` points an
        axis.
    shape : tuple of int, default=None
        Non-Cartesian: image grid of the maps, ``(y, x)`` or ``(z, y, x)``;
        ``None`` for the one BART estimates from ``traj``.
    phase_pole : int, default=None
        Gauss-Newton step after which the phase poles the maps share are
        detected and moved into the image (``nlinv --phase-pole``); 0 after
        every step, ``None`` never. At a shared phase pole the smoothness of
        the maps drives every coil's sensitivity towards zero, and a coil
        combination over them goes dark there. BART refuses the detection on
        a grid with an axis no longer than a twentieth of its longest, rounded
        up: the grid of the central lines, so a volume of fewer than 3
        partitions at the default ``size``.
    sobolev : float, default=None
        Sobolev weight ``a`` of the sensitivities on the fitting grid
        (``nlinv -a``); ``None`` for BART's, scaled from the image grid to the
        fitting grid. A lower weight lets the maps follow sensitivities that
        change fast across the grid, such as those of a slab whose end
        partitions carry signal and wrap onto each other.
    crop : float, default=None
        Cartesian: the maps are set to zero where the ESPIRiT eigenvalue of
        ``kspace`` (``ecalib``, the central lines) is at most ``crop``, as
        ESPIRiT's own crop does; ``None`` keeps them everywhere. Voxels outside
        the support then leave every aliasing set of a SENSE unfolding.
    margin : int, default=0
        Cartesian, with ``crop``: voxels, a ball's radius, by which the support
        is grown, so that an object moved by up to that much stays inside it.
    normalize : bool, default=True
        Divide the maps by their root sum of squares over the coils. False
        keeps ``nlinv``'s sensitivities as fitted, whose norm falls off
        outside the object: a SENSE image over them is the object times that
        norm, and voxels of low norm weigh little in an unfolding. A single
        coil's map is one either way.

    Returns
    -------
    torch.Tensor
        Complex maps on the device of ``kspace``: of the shape of ``kspace``
        for Cartesian data, ``(coils, *shape)`` otherwise. k-space on a CUDA
        device is fitted on the GPU by BART's own ``nlinv -g``.

    Raises
    ------
    ~bartorch.BartError
        If ``phase_pole`` is set for a grid too thin for BART's detection.
    ValueError
        If ``crop`` is set for non-Cartesian data.
    """
    kspace = kspace.to(torch.complex64)
    options = {} if phase_pole is None else {"phase_pole": int(phase_pole)}
    if sobolev is not None:
        options["alpha"] = float(sobolev)
    if traj is not None:
        if crop is not None:
            raise ValueError("crop is for Cartesian k-space")
        return _radial_maps(kspace, traj, radius, shape, normalize, **options)
    flat = kspace.ndim == 3
    volume = kspace[:, None] if flat else kspace
    maps = _cartesian_maps(volume, size, normalize, **options)
    if crop is not None:
        maps = maps * _support(volume, size, float(crop), int(margin))
    return maps[:, 0] if flat else maps
