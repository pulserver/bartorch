"""Calibrated k-space kernels: lattice GRAPPA, SPIRiT and split-slice GRAPPA."""

from __future__ import annotations

import math

import torch

from bartorch._fourier import fft
from bartorch._util import casorati

__all__ = []


def _patches(kspace: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Return every whole ``size`` block of ``(coils, *grid)`` k-space as a row.

    ``(blocks, coils * prod(size))``.
    """
    axes = tuple(range(-len(size), 0))
    return casorati(kspace, size, axes).transpose(0, 1)


def _ridge(sources: torch.Tensor, targets: torch.Tensor, lambda_: float) -> torch.Tensor:
    """Return the ridge solution ``W`` of ``sources W = targets``.

    It minimises ``|sources W - targets|^2 + mu |W|^2``, with ``mu`` equal to
    ``lambda_`` times the mean squared column norm of ``sources``.
    """
    normal = sources.mH @ sources
    scale = lambda_ * torch.linalg.matrix_norm(sources) ** 2 / sources.shape[1]
    normal = normal + scale * torch.eye(normal.shape[0], dtype=normal.dtype, device=normal.device)
    return torch.linalg.solve(normal, sources.mH @ targets)


def spirit_kernel(
    calibration: torch.Tensor, size: int | tuple[int, ...] = 5, lambda_: float = 1e-3
) -> torch.Tensor:
    """Return the SPIRiT kernel: each sample predicted from its neighbourhood in every coil.

    Fitted by regularised least squares on every whole block of the
    calibration region: coil ``c``'s sample at a block's centre from all
    samples of the block but itself.

    Parameters
    ----------
    calibration : torch.Tensor
        Fully sampled ``(coils, *grid)`` k-space, the calibration region.
    size : int or tuple of int, default=5
        Kernel extent along each grid axis, odd.
    lambda_ : float, default=1e-3
        Tikhonov weight, relative to the mean squared source.

    Returns
    -------
    torch.Tensor
        ``(coils, coils, *size)``: entry ``[c, d, *offset]`` weighs coil
        ``d``'s sample at ``offset - size // 2`` from the target. The target
        itself has weight zero.

    Raises
    ------
    ValueError
        If a kernel extent is even or exceeds the calibration region.

    Examples
    --------
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> kspace = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> kernels_tools.spirit_kernel(kspace[:, 6:18, 6:18], 5).shape
    torch.Size([4, 4, 5, 5])
    """
    ndim = calibration.ndim - 1
    size = (size,) * ndim if isinstance(size, int) else tuple(size)
    if any(n % 2 == 0 for n in size):
        raise ValueError(f"a SPIRiT kernel is centred on its target: extents {size} must be odd")
    if any(n > g for n, g in zip(size, calibration.shape[1:])):
        raise ValueError(
            f"a {size} kernel does not fit the calibration region {tuple(calibration.shape[1:])}"
        )
    coils, taps = calibration.shape[0], math.prod(size)
    rows = _patches(calibration, size)
    centre = taps // 2
    kernel = torch.zeros(coils, coils * taps, dtype=rows.dtype, device=rows.device)
    for coil in range(coils):
        target = coil * taps + centre
        keep = torch.arange(coils * taps, device=rows.device) != target
        kernel[coil, keep] = _ridge(rows[:, keep], rows[:, target : target + 1], lambda_)[:, 0]
    return kernel.reshape(coils, coils, *size)


def spirit_weights(kernel: torch.Tensor, grid: tuple[int, ...]) -> torch.Tensor:
    """Return the image-domain form of a SPIRiT kernel on a grid: the coil mixing at every voxel.

    Applying the kernel to centred, unitary k-space of shape
    ``(coils, *grid)`` equals transforming to the image, mixing the coils at
    each voxel by these weights, and transforming back.

    Parameters
    ----------
    kernel : torch.Tensor
        ``(coils, coils, *size)``, as :func:`spirit_kernel` returns it.
    grid : tuple of int
        The k-space grid, each axis at least the kernel's extent.

    Returns
    -------
    torch.Tensor
        ``(coils, coils, *grid)``: output coil, input coil, voxel.

    Examples
    --------
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> kspace = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> kernel = kernels_tools.spirit_kernel(kspace[:, 6:18, 6:18], 5)
    >>> kernels_tools.spirit_weights(kernel, (24, 24)).shape
    torch.Size([4, 4, 24, 24])
    """
    size = tuple(kernel.shape[2:])
    padded = torch.zeros(*kernel.shape[:2], *grid, dtype=kernel.dtype, device=kernel.device)
    flipped = torch.flip(kernel, dims=tuple(range(2, kernel.ndim)))
    index = tuple(slice(g // 2 - n // 2, g // 2 - n // 2 + n) for g, n in zip(grid, size))
    padded[(slice(None), slice(None), *index)] = flipped
    axes = tuple(range(2, kernel.ndim))
    return fft(padded, axes, inverse=True, unitary=True) * math.sqrt(math.prod(grid))


def slice_grappa_kernel(
    bands: torch.Tensor,
    encoding: torch.Tensor,
    size: int | tuple[int, ...] = (3, 5),
    lambda_: float = 1e-3,
) -> torch.Tensor:
    """Return split-slice GRAPPA kernels that separate the bands of collapsed multiband k-space.

    Each band contributes to the collapsed k-space with a line-dependent
    encoding weight (e.g. the blipped-CAIPI phase). Calibration uses separate
    training sets for each band. For band ``b``, the split-slice
    leakage-blocking objective fits the target signal from band ``b`` and
    penalizes signal from all other bands.

    Parameters
    ----------
    bands : torch.Tensor
        ``(bands, coils, lines, *rest)`` single-band calibration k-space, on
        the lattice of the acquired lines.
    encoding : torch.Tensor
        ``(bands, lines)``: the weight band ``b`` takes on each line of the
        collapsed k-space.
    size : int or tuple of int, default=(3, 5)
        Kernel extent along lines and the remaining axes, odd.
    lambda_ : float, default=1e-3
        Tikhonov weight, relative to the mean squared source.

    Returns
    -------
    torch.Tensor
        ``(bands, coils, coils * prod(size))``: the weights of each band's
        centre sample on a block of collapsed k-space.

    Examples
    --------
    Two slices, the second shifted by half the field of view along y:

    >>> import torch
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> bands = torch.stack([tools.phantom(24, coils=4, kspace=True)[:, 0]] * 2)
    >>> encoding = torch.ones(2, 24, dtype=torch.complex64)
    >>> encoding[1, 1::2] = -1
    >>> kernels_tools.slice_grappa_kernel(bands, encoding, (3, 3)).shape
    torch.Size([2, 4, 36])
    """
    count, coils = bands.shape[:2]
    ndim = bands.ndim - 2
    size = (size,) * ndim if isinstance(size, int) else tuple(size)
    shape = (1, -1) + (1,) * (ndim - 1)
    encoded = bands * encoding.reshape(count, 1, *shape[1:]).to(bands.dtype)
    centre = math.prod(size) // 2
    sources = torch.cat([_patches(encoded[b], size) for b in range(count)])
    kernels = []
    for band in range(count):
        targets = torch.cat(
            [
                _patches(encoded[b], size)[:, centre :: math.prod(size)]
                if b == band
                else torch.zeros_like(_patches(encoded[b], size)[:, centre :: math.prod(size)])
                for b in range(count)
            ]
        )
        kernels.append(_ridge(sources, targets, lambda_).T)
    return torch.stack(kernels)


def slice_grappa(
    collapsed: torch.Tensor, kernels: torch.Tensor, size: int | tuple[int, ...] = (3, 5)
) -> torch.Tensor:
    """Return each band's k-space separated from collapsed multiband k-space by split-slice GRAPPA.

    Parameters
    ----------
    collapsed : torch.Tensor
        ``(coils, lines, *rest)`` k-space on the lattice of the acquired lines.
    kernels : torch.Tensor
        ``(bands, coils, coils * prod(size))`` from :func:`slice_grappa_kernel`.
    size : int or tuple of int, default=(3, 5)
        The kernels' extent.

    Returns
    -------
    torch.Tensor
        ``(bands, coils, lines, *rest)``, each band carrying the weight per
        line it was encoded with; zero-padded at the edges.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> bands = torch.stack([tools.phantom(24, coils=4, kspace=True)[:, 0]] * 2)
    >>> encoding = torch.ones(2, 24, dtype=torch.complex64)
    >>> encoding[1, 1::2] = -1
    >>> kernels = kernels_tools.slice_grappa_kernel(bands, encoding, (3, 3))
    >>> collapsed = (bands * encoding[:, None, :, None]).sum(0)
    >>> kernels_tools.slice_grappa(collapsed, kernels, (3, 3)).shape
    torch.Size([2, 4, 24, 24])
    """
    ndim = collapsed.ndim - 1
    size = (size,) * ndim if isinstance(size, int) else tuple(size)
    pad = []
    for n in reversed(size):
        pad += [n // 2, n // 2]
    padded = torch.nn.functional.pad(collapsed.unsqueeze(0), pad).squeeze(0)
    rows = _patches(padded, size)
    out = torch.einsum("bcs,ns->bcn", kernels, rows)
    return out.reshape(kernels.shape[0], kernels.shape[1], *collapsed.shape[1:])


def _lattice(cell: torch.Tensor, ndim: int) -> torch.Tensor:
    cell = torch.as_tensor(cell, dtype=torch.bool).cpu()
    if cell.ndim != ndim:
        raise ValueError(f"the sampling cell has {cell.ndim} axes; the k-space grid has {ndim}")
    if not cell.any():
        raise ValueError("the sampling cell samples nothing")
    return cell


def _sources(
    cell: torch.Tensor, size: tuple[int, ...]
) -> list[tuple[tuple[int, ...], torch.Tensor]]:
    """Return each skipped cell position with the offsets of the acquired samples around it.

    The offsets lie within a ``size`` block centred on the position.
    """
    block = torch.stack(
        torch.meshgrid(*[torch.arange(n) - n // 2 for n in size], indexing="ij"), -1
    ).reshape(-1, len(size))
    period = torch.tensor(cell.shape)
    classes = []
    for target in torch.nonzero(~cell):
        offsets = block[cell[tuple(((target + block) % period).T)]]
        classes.append((tuple(int(t) for t in target), offsets))
    return classes


def grappa_kernel(
    calibration: torch.Tensor,
    cell: torch.Tensor,
    size: int | tuple[int, ...] = 5,
    lambda_: float = 1e-3,
) -> list[tuple[tuple[int, ...], torch.Tensor, torch.Tensor]]:
    """Calibrate GRAPPA kernels for a periodic Cartesian sampling pattern.

    The lattice repeats ``cell`` from the first sample of every grid axis;
    a regular ``R`` along one axis is a cell of ``R`` entries with one
    ``True``, a CAIPI lattice a two-axis cell with one sample per row. Each
    position the cell skips gets its own kernel, fitted by regularised
    least squares on every whole block of the calibration region: all coils
    at that position from the samples the lattice acquires inside a
    ``size`` block centred on it.

    Parameters
    ----------
    calibration : torch.Tensor
        Fully sampled ``(coils, *grid)`` k-space, the calibration region.
    cell : torch.Tensor
        Boolean sampling pattern of one lattice period, one axis per grid
        axis (extent 1 along an axis sampled in full).
    size : int or tuple of int, default=5
        Kernel extent along each grid axis, odd.
    lambda_ : float, default=1e-3
        Tikhonov weight, relative to the mean squared source.

    Returns
    -------
    list of tuple
        One ``(position, offsets, weights)`` per skipped cell position.

    Raises
    ------
    ValueError
        If a kernel extent is even or exceeds the calibration region, or the
        cell does not match the grid or samples nothing.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> kspace = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> cell = torch.tensor([[True], [False]])
    >>> kernels = kernels_tools.grappa_kernel(kspace[:, 6:18, 6:18], cell, 3)
    >>> len(kernels)
    1
    """
    ndim = calibration.ndim - 1
    size = (size,) * ndim if isinstance(size, int) else tuple(size)
    if any(n % 2 == 0 for n in size):
        raise ValueError(f"a GRAPPA kernel is centred on its target: extents {size} must be odd")
    grid = tuple(calibration.shape[1:])
    if any(n > g for n, g in zip(size, grid)):
        raise ValueError(f"a {size} kernel does not fit the calibration region {grid}")
    cell = _lattice(cell, ndim)
    half = [n // 2 for n in size]
    inner = tuple(slice(h, g - h) for h, g in zip(half, grid))
    targets = calibration[(slice(None), *inner)].reshape(calibration.shape[0], -1).T
    kernels = []
    for position, offsets in _sources(cell, size):
        sources = (
            torch.stack(
                [
                    calibration[
                        (
                            slice(None),
                            *(
                                slice(h + d, g - h + d)
                                for h, d, g in zip(half, offset.tolist(), grid)
                            ),
                        )
                    ]
                    for offset in offsets
                ],
                1,
            )
            .reshape(calibration.shape[0] * len(offsets), -1)
            .T
        )
        weights = _ridge(sources, targets, lambda_).T
        kernels.append((position, offsets, weights))
    return kernels


def lattice_cell(pattern: torch.Tensor) -> torch.Tensor:
    """Return the cell of one lattice period of a sampling pattern, from grid index 0.

    Each axis takes the smallest period with which the pattern repeats over
    its acquired range, whether or not it divides the axis, so lines a
    partial Fourier acquisition leaves out do not break the period; an axis
    sampled in full has period 1. The result is the ``cell``
    :func:`grappa_kernel` and :func:`grappa` take, with ``origin`` all zeros.

    Parameters
    ----------
    pattern : torch.Tensor
        Boolean ``(*grid)`` sampling pattern.

    Returns
    -------
    torch.Tensor
        Boolean cell, one axis per grid axis.

    Raises
    ------
    ValueError
        If the pattern samples nothing.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> pattern = torch.zeros(12, 8, dtype=torch.bool)
    >>> pattern[::3] = True
    >>> kernels_tools.lattice_cell(pattern).flatten()
    tensor([ True, False, False])
    """
    pattern = torch.as_tensor(pattern, dtype=torch.bool).cpu()
    if not pattern.any():
        raise ValueError("the sampling pattern samples nothing")
    periods = tuple(_acquired_period(pattern, axis) for axis in range(pattern.ndim))
    folded = pattern
    for axis, p in enumerate(periods):
        n = folded.shape[axis]
        pad = [0, 0] * folded.ndim
        pad[2 * (folded.ndim - 1 - axis) + 1] = -n % p
        folded = torch.nn.functional.pad(folded.to(torch.uint8), pad).bool()
        shape = list(folded.shape)
        folded = folded.reshape(*shape[:axis], -1, p, *shape[axis + 1 :]).any(dim=axis)
    return folded


def _acquired_period(pattern: torch.Tensor, axis: int) -> int:
    """Smallest shift along ``axis`` that maps the pattern onto itself within its acquired range."""
    n = pattern.shape[axis]
    others = tuple(a for a in range(pattern.ndim) if a != axis)
    lines = (pattern.any(dim=others) if others else pattern).nonzero().flatten()
    first, last = int(lines.min()), int(lines.max())
    for p in range(1, last - first + 1):
        here = pattern.narrow(axis, first, last - first + 1 - p)
        there = pattern.narrow(axis, first + p, last - first + 1 - p)
        if torch.equal(here, there):
            return p
    return n


def grappa(
    kspace: torch.Tensor,
    kernels: list[tuple[tuple[int, ...], torch.Tensor, torch.Tensor]],
    cell: torch.Tensor,
    origin: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Return ``(coils, *grid)`` k-space with the samples its lattice skips filled by GRAPPA.

    The acquired samples are returned unchanged; a source beyond the grid
    edge counts as zero.

    Parameters
    ----------
    kspace : torch.Tensor
        ``(coils, *grid)`` k-space on the full grid.
    kernels : list of tuple
        As :func:`grappa_kernel` returns them for the same ``cell``.
    cell : torch.Tensor
        The boolean sampling pattern of one lattice period.
    origin : tuple of int, default=None
        Grid index of the cell's first entry, per axis; ``None`` anchors the
        lattice at the first sample of every axis.

    Returns
    -------
    torch.Tensor
        The filled k-space, on the device of ``kspace``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> from bartorch.tools import _grappa as kernels_tools
    >>> kspace = tools.phantom(24, coils=4, kspace=True)[:, 0]
    >>> cell = torch.tensor([[True], [False]])
    >>> sampled = cell.repeat(12, 24)
    >>> kernels = kernels_tools.grappa_kernel(kspace[:, 6:18, 6:18], cell, 3)
    >>> filled = kernels_tools.grappa(kspace * sampled, kernels, cell)
    >>> bool((filled[:, ~sampled] != 0).all())
    True
    """
    coils, grid = kspace.shape[0], tuple(kspace.shape[1:])
    cell = _lattice(cell, len(grid))
    reach = [
        max(int(o[:, axis].abs().max()) for _, o, _ in kernels) if kernels else 0
        for axis in range(len(grid))
    ]
    pad = []
    for r in reversed(reach):
        pad += [r, r]
    padded = torch.nn.functional.pad(kspace.unsqueeze(0), pad).squeeze(0).reshape(coils, -1)
    strides = torch.tensor(
        [
            math.prod(g + 2 * r for g, r in zip(grid[axis + 1 :], reach[axis + 1 :]))
            for axis in range(len(grid))
        ],
        device=kspace.device,
    )
    filled = kspace.clone()
    flat = filled.reshape(coils, -1)
    for position, offsets, weights in kernels:
        axes = [
            torch.arange((p + o) % n, g, n, device=kspace.device)
            for p, o, g, n in zip(position, origin or (0,) * len(grid), grid, cell.shape)
        ]
        if any(len(a) == 0 for a in axes):
            continue
        points = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(grid))
        base = ((points + torch.tensor(reach, device=kspace.device)) * strides).sum(-1)
        shift = (offsets.to(kspace.device) * strides).sum(-1)
        sources = padded[:, base[None, :] + shift[:, None]].reshape(coils * len(offsets), -1)
        target = (
            points
            * torch.tensor(
                [math.prod(grid[a + 1 :]) for a in range(len(grid))], device=kspace.device
            )
        ).sum(-1)
        flat[:, target] = weights.to(kspace.device, kspace.dtype) @ sources
    return filled
