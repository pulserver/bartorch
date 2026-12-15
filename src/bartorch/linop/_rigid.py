"""Rigid transforms of a grid by Fourier shears: unitary, and circular."""

from __future__ import annotations

import math

import torch

from bartorch.linop._base import LinearOperator

__all__ = ["RigidTransform"]

#: The axis of ``(x, y, z)`` along which each beam shear of a turn moves the
#: grid, in the order the shears apply. ``z`` comes once, so a slab thin along
#: it is sheared across its partitions once.
SHEAR_AXES = (0, 1, 2, 1, 0)

#: Most Gauss-Newton steps of the split of a rotation into its shears, and the
#: largest entry of the error of their product at which the split stops.
SPLIT_STEPS = 50
SPLIT_TOLERANCE = 1e-13

# The entries of its row that each shear of SHEAR_AXES has free: the second
# shear along y leaves out x, so the five shears have the nine coefficients of
# U L U, an upper, a lower and an upper unit triangular matrix.
_FREE = ((1, 2), (2,), (0, 1), (0, 2), (1, 2))


def _rows(theta: torch.Tensor) -> list[torch.Tensor]:
    rows, at = [], 0
    for free in _FREE:
        row = [theta.new_zeros(())] * 3
        for axis in free:
            row[axis] = theta[at]
            at += 1
        rows.append(torch.stack(row))
    return rows


def _product(theta: torch.Tensor) -> torch.Tensor:
    unit = torch.eye(3, dtype=theta.dtype)
    product = unit
    for axis, row in zip(SHEAR_AXES, _rows(theta)):
        product = (unit + torch.outer(unit[axis], row)) @ product
    return product


def split_rotation(rotation) -> list[torch.Tensor]:
    r"""The rows of the five beam shears whose product is ``rotation``.

    Shear :math:`j` adds :math:`u_j \cdot r` to the coordinate
    ``SHEAR_AXES[j]`` of :math:`r = (x, y, z)`, and
    :math:`R = (I + e_{a_5} u_5^T) \cdots (I + e_{a_1} u_1^T)`. The nine
    coefficients are those of :math:`R = U L U'`, unit triangular, and one
    of them is free: Gauss-Newton steps of least norm from the split of the
    skew part of :math:`R` into halves, which is Paeth's to second order in
    the angle, settle on the one closest to it. A turn in one plane comes
    out as Paeth's three shears, :math:`-\tan(\theta/2)`,
    :math:`\sin\theta`, :math:`-\tan(\theta/2)`.

    Parameters
    ----------
    rotation : array_like
        ``(3, 3)`` rotation matrix acting on ``(x, y, z)`` column vectors,
        orthogonal to 1e-9; the nearest rotation is split.

    Returns
    -------
    list of torch.Tensor
        Five ``(3,)`` float64 rows, the entry along the shear's own axis zero.

    Raises
    ------
    ValueError
        If ``rotation`` is not a rotation, or the steps do not settle, as for
        a half turn.
    """
    rotation = torch.as_tensor(rotation, dtype=torch.float64).reshape(3, 3).cpu()
    unit = torch.eye(3, dtype=torch.float64)
    if (rotation.T @ rotation - unit).abs().max() > 1e-9 or torch.linalg.det(rotation) < 0:
        raise ValueError(f"not a rotation matrix: {rotation.tolist()}")
    # The nearest rotation, to the last bit: the shears' product is one
    # exactly, and a matrix a few ulps off one has no split to settle on.
    left, _, right = torch.linalg.svd(rotation)
    rotation = left @ right
    w1 = (rotation[2, 1] - rotation[1, 2]) / 2
    w2 = (rotation[0, 2] - rotation[2, 0]) / 2
    w3 = (rotation[1, 0] - rotation[0, 1]) / 2
    theta = torch.stack([-w3 / 2, w2 / 2, -w1 / 2, -w2, w1, w3, -w1 / 2, -w3 / 2, w2 / 2])
    for _ in range(SPLIT_STEPS):
        error = (_product(theta) - rotation).reshape(9)
        if float(error.abs().max()) <= SPLIT_TOLERANCE:
            return [row.detach() for row in _rows(theta)]
        jacobian = torch.autograd.functional.jacobian(lambda t: _product(t).reshape(9), theta)
        theta = theta - torch.linalg.pinv(jacobian) @ error
    raise ValueError(
        f"the shears of this rotation did not settle in {SPLIT_STEPS} steps: {rotation.tolist()}"
    )


def _offsets(rows: list[torch.Tensor], shift) -> list[float]:
    """Constant moves of the shears that make their composition end ``shift`` away.

    The last shear along each axis takes the move along it; the shears after
    it carry it on, so the three solve a unit triangular system.
    """
    shift = torch.as_tensor(shift, dtype=torch.float64).reshape(3).cpu()
    unit = torch.eye(3, dtype=torch.float64)
    taking = {axis: at for at, axis in enumerate(SHEAR_AXES)}
    after = [unit] * len(SHEAR_AXES)
    for at in range(len(SHEAR_AXES) - 2, -1, -1):
        later = SHEAR_AXES[at + 1]
        after[at] = after[at + 1] @ (unit + torch.outer(unit[later], rows[at + 1]))
    columns = torch.stack([after[taking[axis]][:, axis] for axis in range(3)], dim=1)
    moves = torch.linalg.solve(columns, shift)
    offsets = [0.0] * len(SHEAR_AXES)
    for axis in range(3):
        offsets[taking[axis]] = float(moves[axis])
    return offsets


def card_kernels(device):
    """The library, where it carries the shot kernels and ``device`` is a card; else ``None``."""
    if torch.device(device).type != "cuda":
        return None
    from bartorch._lib import library

    lib = library()
    built = getattr(lib, "bartorch_rows_built", None)
    return lib if built is not None and built() else None


def on_card(name: str, device, *args) -> None:
    """Run the library's pass ``name`` on the current stream of ``device``'s card.

    Off a card, as a stand-in library is called in the tests, it gets no stream.
    """
    device = torch.device(device)
    if device.type != "cuda":
        error = getattr(card_kernels(device), name)(*args, None)
    else:
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device).cuda_stream
            error = getattr(card_kernels(device), name)(*args, stream)
    if error:
        raise RuntimeError(f"{name} failed with CUDA error {error}")


def _ramp(grid, axis, slopes, moved, device) -> torch.Tensor:
    """Phase that moves each line along ``axis`` by ``moved + slopes . n`` voxels, on its spectrum.

    ``n`` counts voxels from the grid's centre, ``(i - size // 2)``, along the
    other axes; the frequencies are the transform's own, in cycles per voxel.
    """
    delta = torch.full((1, 1, 1), float(moved), dtype=torch.float64, device=device)
    for other in range(3):
        if other == axis or float(slopes[other]) == 0.0:
            continue
        at = 2 - other
        view = [1, 1, 1]
        view[at] = grid[at]
        counts = torch.arange(grid[at], dtype=torch.float64, device=device) - grid[at] // 2
        delta = delta + float(slopes[other]) * counts.view(view)
    at = 2 - axis
    view = [1, 1, 1]
    view[at] = grid[at]
    frequency = torch.fft.fftfreq(grid[at], dtype=torch.float64, device=device).view(view)
    angle = (-2 * math.pi) * frequency * delta
    return torch.polar(torch.ones_like(angle), angle).to(torch.complex64)


class _Shears:
    """The beam shears of one rigid transform of a ``(z, y, x)`` grid, as phase ramps."""

    def __init__(self, grid, voxel_size, rotation=None, shift=None):
        self.grid = tuple(int(n) for n in grid)
        if len(self.grid) != 3:
            raise ValueError(f"a rigid transform moves a (z, y, x) grid, not {self.grid}")
        size = torch.tensor([float(v) for v in voxel_size], dtype=torch.float64).flip(0)
        rows = (
            split_rotation(rotation)
            if rotation is not None
            else [torch.zeros(3, dtype=torch.float64)] * len(SHEAR_AXES)
        )
        offsets = _offsets(rows, shift if shift is not None else torch.zeros(3))
        self.passes = []
        for axis, row, offset in zip(SHEAR_AXES, rows, offsets):
            # Physical slopes in voxels along the axis per voxel of the others.
            slopes = row * size / size[axis]
            moved = offset / float(size[axis])
            if float(slopes.abs().max()) == 0.0 and moved == 0.0:
                continue
            self.passes.append((axis, slopes, moved))
        self._ramps: dict[torch.device, list] = {}

    def prepare(self, device) -> None:
        """Make the ramps applying on ``device`` needs, unless a kernel makes them in place."""
        if card_kernels(device) is None:
            self._ramps_on(device)

    def _ramps_on(self, device) -> list:
        device = torch.device(device)
        if device not in self._ramps:
            self._ramps[device] = [
                (-1 - axis, _ramp(self.grid, axis, slopes, moved, device))
                for axis, slopes, moved in self.passes
            ]
        return self._ramps[device]

    def apply(self, x: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        """The grid ``(..., z, y, x)`` moved, or back with ``adjoint``; ``x`` if nothing moves."""
        if not self.passes:
            return x
        passes = reversed(self.passes) if adjoint else self.passes
        if x.dtype == torch.complex64 and card_kernels(x.device) is not None:
            nz, ny, nx = self.grid
            source = x.contiguous()
            moved_grid = torch.empty_like(source)
            for axis, slopes, moved in passes:
                lo, hi = (other for other in range(3) if other != axis)
                on_card(
                    "bartorch_shear_pass",
                    x.device,
                    source.data_ptr(),
                    moved_grid.data_ptr(),
                    source.numel() // (nz * ny * nx),
                    nz,
                    ny,
                    nx,
                    axis,
                    float(slopes[lo]),
                    float(slopes[hi]),
                    float(moved),
                    int(adjoint),
                )
                source = moved_grid
            return moved_grid
        ramps = self._ramps_on(x.device)
        for dim, ramp in reversed(ramps) if adjoint else ramps:
            spectrum = torch.fft.fft(x, dim=dim)
            spectrum *= ramp.conj() if adjoint else ramp
            x = torch.fft.ifft(spectrum, dim=dim)
        return x


def RigidTransform(  # noqa: N802  (it is a constructor)
    shape,
    voxel_size: tuple[float, float, float],
    rotation=None,
    shift=None,
) -> LinearOperator:
    r"""The image turned about the centre of its grid and then shifted, by Fourier shears.

    .. math::

        (T x)(r) = x\big(R^{T} (r - d)\big)

    with :math:`r` the position of a voxel, :math:`(i - n/\!/2)` voxels from
    the centre along each axis, in the length unit of ``voxel_size``. The turn
    is five beam shears (:func:`split_rotation`), each a phase ramp between a
    transform along its axis and its inverse, with the shift in the constant
    term of the last shear along each axis: band-limited and circular, what
    leaves one face of the grid enters by the opposite one. Each shear is
    unitary, so :math:`T^H T = I` to the precision of the transforms, and the
    adjoint is the inverse transform. Anisotropic voxels scale each shear's
    slopes by the ratios of the voxel sizes.

    Parameters
    ----------
    shape : tuple of int
        ``(..., z, y, x)``; the transform applies to the last three axes.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of ``shift``.
    rotation : array_like, default=None
        ``(3, 3)`` rotation matrix acting on ``(x, y, z)`` column vectors;
        ``None`` is the identity.
    shift : array_like, default=None
        ``(3,)`` displacement ``(x, y, z)``; ``None`` is zero.

    Returns
    -------
    LinearOperator
        From ``shape`` to ``shape``, applied in Python on the device of its
        input.

    Raises
    ------
    ValueError
        If ``shape`` has fewer than three axes or ``rotation`` is not a
        rotation the shears can split.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop
    >>> T = linop.RigidTransform((8, 16, 16), (1.0, 1.0, 1.0), shift=(2.0, 0.0, 0.0))
    >>> x = torch.zeros(8, 16, 16, dtype=torch.complex64)
    >>> x[4, 8, 8] = 1
    >>> int(T(x).abs().flatten().argmax()) == 4 * 256 + 8 * 16 + 10
    True
    """
    shape = tuple(int(n) for n in shape)
    if len(shape) < 3:
        raise ValueError(f"a rigid transform moves a (..., z, y, x) grid, not {shape}")
    shears = _Shears(shape[-3:], voxel_size, rotation, shift)

    def forward(x):
        return shears.apply(x)

    def adjoint(y):
        return shears.apply(y, adjoint=True)

    return LinearOperator.from_callbacks(shape, shape, forward, adjoint, normal=lambda x: x)
