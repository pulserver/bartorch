"""Rigid motion between the shots of a segmented 3D acquisition: its encoding and its pose fit."""

from __future__ import annotations

import contextlib
import math

import torch

__all__ = [
    "ShotSense",
    "estimate_rigid_motion",
    "estimate_shot_poses",
    "rigid_encoding",
    "shot_sense",
]

#: Tolerance the transforms of an encoding whose normal the octet kernels apply
#: are planned at. That normal is the exact transforms' to 1e-6, and a solve's
#: right-hand side is the encoding's adjoint of the data: at the library's 1e-3
#: it is not the adjoint of the operator whose normal is applied, and conjugate
#: gradients amplify the difference. On a posed 36 x 440 x 440 slab of twelve
#: coils, 20 steps from a start image land 5e-2 from the solve through
#: transforms at 1e-6 with the adjoint at 1e-3, 4e-3 at 1e-4 and 5e-4 at 1e-5,
#: where the transforms' own normal at 1e-3 lands 2e-3 from it. The adjoint,
#: taken once a solve, takes 0.36 s at 1e-5 on an A40 against 0.07 s at 1e-3.
TOEPLITZ_TOLERANCE = 1e-5


def _lines(masks: torch.Tensor):
    if masks.ndim != 3:
        raise ValueError(f"masks must be (shots, z, y), got shape {tuple(masks.shape)}")
    if int(masks.sum(dim=0).max()) > 1:
        raise ValueError("a line is placed by more than one shot")
    # In lexicographic order, so shot by shot: `_per_shot` relies on it.
    shot, partition, line = torch.nonzero(masks, as_tuple=True)
    return shot, partition, line


def _per_shot(values: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """Sums of ``values`` over each shot's lines, along its first axis.

    ``sizes`` counts each shot's lines. The lines come shot by shot, so a
    shot's sum is a reduction over one slice, which repeats to the bit on a
    card; an ``index_add_`` adds atomically there, and in a different order
    from one call to the next.
    """
    return torch.stack([part.sum(0) for part in values.split(sizes)])


def _poses(count: int, rotations, shifts) -> tuple[torch.Tensor, torch.Tensor]:
    turn = torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone()
    move = torch.zeros((count, 3), dtype=torch.float64)
    if rotations is not None:
        turn = torch.as_tensor(rotations, dtype=torch.float64).reshape(count, 3, 3).clone()
    if shifts is not None:
        move = torch.as_tensor(shifts, dtype=torch.float64).reshape(count, 3).clone()
    return turn, move


def _wavenumbers(partition, line, shape, voxel):
    """Scanner-frame wavenumbers ``(lines, x, 3)``, ``(x, y, z)``, per unit of ``voxel``."""
    nz, ny, nx = shape
    vz, vy, vx = voxel
    kx = (torch.arange(nx, dtype=torch.float64) - nx // 2) / (nx * vx)
    ky = (line.double() - ny // 2) / (ny * vy)
    kz = (partition.double() - nz // 2) / (nz * vz)
    count = line.numel()
    return torch.stack(
        [kx.expand(count, nx), ky[:, None].expand(count, nx), kz[:, None].expand(count, nx)],
        dim=-1,
    )


def _sampling(wavenumbers, shot, turn, move, shape, voxel):
    """Trajectory in grid units and the shift phase of each sample under the shots' poses."""
    nz, ny, nx = shape
    vz, vy, vx = voxel
    rotated = torch.einsum("lji,lsj->lsi", turn[shot], wavenumbers)
    extent = torch.tensor([nx * vx, ny * vy, nz * vz], dtype=torch.float64)
    traj = (rotated * extent).float()
    phase = torch.exp(-2j * math.pi * (wavenumbers * move[shot][:, None]).sum(-1))
    return traj, rotated, phase.to(torch.complex64)


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([zero, -z, y], -1),
            torch.stack([z, zero, -x], -1),
            torch.stack([-y, x, zero], -1),
        ],
        -2,
    )


def rigid_encoding(
    maps: torch.Tensor,
    masks: torch.Tensor,
    voxel_size: tuple[float, float, float],
    rotations: torch.Tensor | None = None,
    shifts: torch.Tensor | None = None,
    *,
    toeplitz: bool | None = False,
    device=None,
):
    r"""SENSE encoding of a segmented 3D acquisition whose shots each read the object in a pose.

    Shot :math:`s` reads, on its lines, the object turned by :math:`R_s`
    about the centre of the grid and then shifted by :math:`d_s`:
    :math:`y_s(k) = e^{-2\pi i\, k \cdot d_s}\, \mathcal{F}[S x](R_s^{T} k)`,
    with :math:`k` the wavenumber of the sample in the scanner frame. The
    coil sensitivities turn and shift with the object, which holds for the
    small turns of a head between shots; :class:`ShotSense` keeps them
    fixed. The samples a turn moves off the grid are read by
    :class:`~bartorch.linop.NoncartesianSense`; at rest the
    operator is :func:`~bartorch.linop.CartesianSense` over the placed lines,
    to the accuracy of the non-uniform transform.

    The normal :math:`A^H A`, which the solvers of :mod:`bartorch.optim`
    apply, is the normal of that :class:`~bartorch.linop.NoncartesianSense`
    over every shot's samples: placing the samples on their lines and taking
    them back is the identity, and a shift is a phase of modulus one, so it
    cancels. With ``toeplitz`` it is the convolution with the samples' point
    spread function, made once when the encoding is built; otherwise it is
    the forward transform followed by the adjoint.

    Parameters
    ----------
    maps : torch.Tensor
        ``(coils, z, y, x)`` coil sensitivities.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed; a line belongs
        to one shot at most.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of ``shifts``.
    rotations : torch.Tensor, default=None
        ``(shots, 3, 3)`` rotation matrices acting on ``(x, y, z)`` column
        vectors; ``None`` is the identity for every shot.
    shifts : torch.Tensor, default=None
        ``(shots, 3)`` displacements ``(x, y, z)``; ``None`` is zero.
    toeplitz : bool or None, default=False
        Apply the normal as a convolution with the point spread function of
        the posed samples rather than as the two transforms; ``None`` does so
        where the octet Toeplitz kernels apply it (on a card, in a CUDA build
        with MathDx), and not otherwise. Only a solve that iterates the normal
        gains: the function is made when the encoding is built, which a
        forward or an adjoint alone pays for nothing. With the kernels the
        function is made in double precision from the samples, once for a set
        of poses -- an encoding over the same poses with other maps takes it
        over -- and convolved whole: on a 36 x 440 x 440 slab of twelve coils
        on an A40 the normal takes half the transforms' time and is within
        1e-6 of the double-precision normal, where the transforms' is within a
        few 1e-3. The encoding's transforms are then planned at
        ``TOEPLITZ_TOLERANCE``, so that a solve's right-hand side is the
        adjoint of the operator whose normal it applies. Without the kernels
        the function's eight sets are convolved one at a time, which takes
        almost three times the transforms' time.
    device : torch.device or str, default=None
        Where the transform runs.

    Returns
    -------
    bartorch.linop.LinearOperator
        From the ``(z, y, x)`` image to ``(coils, z, y, x)`` k-space, centred,
        zero off the placed lines.

    Raises
    ------
    ValueError
        If ``masks`` is not ``(shots, z, y)`` or two shots place one line.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> voxel = (2e-3, 2e-3, 2e-3)
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> E = tools.rigid_encoding(maps, masks, voxel)
    >>> E.ishape, E.oshape
    ((4, 8, 8), (2, 4, 8, 8))
    """
    from bartorch import _finufft, linop
    from bartorch.linop._base import _WithNormal

    coils, *grid = maps.shape
    grid = tuple(int(n) for n in grid)
    if len(grid) != 3:
        raise ValueError(f"maps must be (coils, z, y, x), got shape {tuple(maps.shape)}")
    shot, partition, line = _lines(masks)
    turn, move = _poses(int(masks.shape[0]), rotations, shifts)
    wavenumbers = _wavenumbers(partition, line, grid, voxel_size)
    traj, _, phase = _sampling(wavenumbers, shot, turn, move, grid, voxel_size)
    on = torch.device(device) if device is not None else maps.device
    octets = on.type == "cuda" and _finufft.paired_built() and _finufft.using_octet_kernels()
    if toeplitz is None:
        toeplitz = octets
    planning = (
        _finufft.planned_at(TOEPLITZ_TOLERANCE) if toeplitz and octets else contextlib.nullcontext()
    )
    with planning:
        reads = linop.NoncartesianSense(
            maps.to(torch.complex64),
            grid,
            traj=traj.to(on),
            weights=phase.to(on),
            toeplitz=toeplitz,
            device=device,
        )
    count, nx = line.numel(), grid[-1]
    where = (partition.to(on), line.to(on))

    def place(samples):
        kspace = torch.zeros((coils, *grid), dtype=samples.dtype, device=samples.device)
        kspace[:, where[0].to(samples.device), where[1].to(samples.device)] = samples
        return kspace

    def take(kspace):
        return kspace[:, where[0].to(kspace.device), where[1].to(kspace.device)].contiguous()

    scatter = linop.LinearOperator.from_callbacks((coils, *grid), (coils, count, nx), place, take)
    # A line belongs to one shot, so `take` undoes `place` and the normal is
    # the reads' own: the chain's would place every coil's samples on the
    # grid and take them back at each application.
    return _WithNormal(scatter @ reads, reads.gram())


#: Most partitions the card's pass of :meth:`ShotSense.normal` folds along ``z``
#: in shared memory; a thicker slab is transformed along ``z`` instead.
FOLD_PARTITIONS = 63


def _row_transform(rows: torch.Tensor, size: int) -> torch.Tensor:
    """Rows ``rows`` of the centred unitary DFT of ``size`` points, ``(rows, size)``."""
    centre = size // 2
    wavenumber = rows.to(torch.int64).cpu() - centre
    position = torch.arange(size, dtype=torch.int64) - centre
    # Whole turns are dropped in integers, so the phase is exact for any size.
    turns = torch.remainder(wavenumber[:, None] * position[None, :], size).double() / size
    gain = torch.full_like(turns, size**-0.5)
    return torch.polar(gain, (-2 * math.pi) * turns).to(torch.complex64)


class _ShotLines:
    """One shot's lines at rest: its rows of ``k_y``, the transform onto them, what each reads."""

    def __init__(self, mask: torch.Tensor, grid, device):
        rows = torch.nonzero(mask.any(0)).flatten()
        read = mask[:, rows].to(torch.complex64)[..., None]
        self.rows = rows.to(device)
        self.transform = _row_transform(rows, grid[1]).to(device)
        # Centred along z for the forward transform; for the normal, whose
        # transform along z is a circular convolution, in the order of the
        # plain transform, which a shift of the grid leaves as it is.
        self.read = read.to(device)
        self.folded = torch.fft.ifftshift(read, dim=0).to(device)
        # The same, as one (z, z) matrix per row: F^H diag(read) F.
        partitions = _row_transform(torch.arange(grid[0]), grid[0])
        self.kernels = torch.einsum(
            "kz,kj,kw->jzw", partitions.conj(), read[..., 0], partitions
        ).to(device)


def _centred(values: torch.Tensor, dims: tuple[int, ...], inverse: bool = False) -> torch.Tensor:
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    shifted = torch.fft.ifftshift(values, dim=dims)
    return torch.fft.fftshift(transform(shifted, dim=dims, norm="ortho"), dim=dims)


class ShotSense:
    r"""SENSE encoding of a segmented 3D acquisition, built once at rest and posed per volume.

    Shot :math:`s` reads its lines of the image moved into its pose,
    :math:`A_s = M_s F S\, T_s`, with :math:`T_s` the rigid transform of
    :func:`~bartorch.linop.RigidTransform`: the object turned by
    :math:`R_s` about the centre of the grid and shifted by :math:`d_s`,
    :math:`(T_s x)(r) = x(R_s^T (r - d_s))`. The coil sensitivities
    :math:`S` stay where they are, as a receive array fixed to the scanner
    does; :func:`rigid_encoding` instead moves them with the object. The
    poses are those of :func:`rigid_encoding`, and with sensitivities that do
    not vary the two encodings read the same samples.

    Sensitivities estimated from the data carry a phase common to the coils,
    which may belong to the object, as the phase of the field it sets up
    does. ``moving_phase`` names a phase that moves with the object instead:
    it is taken out of the sensitivities and applied to the image before the
    turn, :math:`A_s x = M_s F (S e^{-i\phi})\, T_s (e^{i\phi} x)`, which at
    rest is the encoding of ``maps`` as given. ``maps[0]`` moves the phase of
    the first coil.

    What does not change from volume to volume is made here, once: the
    sensitivities on the device and, for each shot, the rows of :math:`k_y`
    it reads, the transform onto them and the partitions each row reads.
    :meth:`posed` adds a volume's poses, the shears and their phase ramps, and
    shares the rest. A shot's transform along :math:`y` is onto its own rows
    only, a product with a ``(rows, y)`` matrix; the readout is never
    transformed in the normal, and :math:`z` is transformed in full, the
    shot's partitions differing from row to row. On a card the coil images
    are made, transformed and summed in the library's passes, without being
    written out; on a 36 x 440 x 440 slab of twelve coils in three shots of 28
    rows on an A40 the posed normal takes a third of the time of
    :func:`rigid_encoding`'s, and at rest less than
    :func:`~bartorch.linop.CartesianSense`'s.

    Parameters
    ----------
    maps : torch.Tensor
        ``(coils, z, y, x)`` coil sensitivities.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed; a line belongs
        to one shot at most.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of the shifts.
    device : torch.device or str, default=None
        Where the encoding is kept and runs; ``None`` takes the maps'.
    moving_phase : torch.Tensor, default=None
        ``(z, y, x)`` complex image whose phase :math:`\phi` moves with the
        object rather than with the coils; ``None`` keeps the sensitivities
        whole. Where it is zero, nothing moves.

    Raises
    ------
    ValueError
        If ``maps`` is not ``(coils, z, y, x)``, ``masks`` not ``(shots, z,
        y)`` over the same grid, or two shots place one line.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> voxel = (2e-3, 2e-3, 2e-3)
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> sense = tools.ShotSense(maps, masks, voxel)
    >>> sense.posed().oshape
    (2, 4, 8, 8)
    """

    def __init__(
        self,
        maps: torch.Tensor,
        masks: torch.Tensor,
        voxel_size,
        *,
        device=None,
        moving_phase: torch.Tensor | None = None,
    ):
        coils, *grid = maps.shape
        if len(grid) != 3:
            raise ValueError(f"maps must be (coils, z, y, x), got shape {tuple(maps.shape)}")
        _lines(masks)
        if tuple(masks.shape[1:]) != tuple(grid[:2]):
            raise ValueError(
                f"masks must be (shots, z, y) over the maps' grid {tuple(grid)}, "
                f"got shape {tuple(masks.shape)}"
            )
        self.device = torch.device(device) if device is not None else maps.device
        self.grid = tuple(int(n) for n in grid)
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.maps = maps.to(device=self.device, dtype=torch.complex64).contiguous()
        self.phase = None
        if moving_phase is not None:
            phase = moving_phase.to(device=self.device, dtype=torch.complex64).reshape(self.grid)
            self.phase = torch.where(phase.abs() > 0, phase.sgn(), torch.ones_like(phase))
            self.maps = self.maps * self.phase.conj()
        self.shots = [
            _ShotLines(mask.to(torch.bool).cpu(), self.grid, self.device) for mask in masks
        ]

    def posed(self, rotations=None, shifts=None, phase=None):
        r"""The encoding with each shot in its pose, sharing what this one holds.

        Parameters
        ----------
        rotations : torch.Tensor, default=None
            ``(shots, 3, 3)`` rotation matrices acting on ``(x, y, z)`` column
            vectors; ``None`` is the identity for every shot.
        shifts : torch.Tensor, default=None
            ``(shots, 3)`` displacements ``(x, y, z)``; ``None`` is zero.
        phase : torch.Tensor, default=None
            ``(z, y, x)`` complex image :math:`p` the image is multiplied by
            before the turn, so that it moves with the object: the encoding is
            :math:`A\,\mathrm{diag}(p)` and its normal
            :math:`\mathrm{diag}(\bar p)\, A^H A\, \mathrm{diag}(p)`, one
            pass still. The same as composing with
            :class:`~bartorch.linop.Diagonal`, without its two passes through
            BART; ``None`` is one.

        Returns
        -------
        bartorch.linop.LinearOperator
            From the ``(z, y, x)`` image to ``(coils, z, y, x)`` k-space,
            centred, zero off the placed lines. Its normal is applied in one
            pass over the shots, never forming k-space.
        """
        from bartorch.linop import LinearOperator
        from bartorch.linop._rigid import _Shears

        turn, move = _poses(len(self.shots), rotations, shifts)
        shears = [
            _Shears(self.grid, self.voxel_size, turn[at], move[at]) for at in range(len(self.shots))
        ]
        for shear in shears:
            shear.prepare(self.device)
        weight = self.phase
        if phase is not None:
            phase = phase.to(device=self.device, dtype=torch.complex64).reshape(self.grid)
            weight = phase if weight is None else weight * phase
        coils = self.maps.shape[0]
        return LinearOperator.from_callbacks(
            (coils, *self.grid),
            self.grid,
            lambda x: self._forward(shears, weight, x),
            lambda y: self._adjoint(shears, weight, y),
            lambda x: self._normal(shears, weight, x),
        )

    def _read(self, lines: _ShotLines, image: torch.Tensor) -> torch.Tensor:
        """Each coil's image along ``y`` onto the shot's rows, ``(coils, z, rows, x)``."""
        from bartorch.linop._rigid import card_kernels, on_card

        coils, (nz, ny, nx), rows = self.maps.shape[0], self.grid, lines.rows.numel()
        if card_kernels(self.device) is not None:
            image = image.to(torch.complex64).contiguous()
            read = torch.empty((coils, nz, rows, nx), dtype=torch.complex64, device=self.device)
            on_card(
                "bartorch_rows_read",
                self.device,
                self.maps.data_ptr(),
                image.data_ptr(),
                lines.transform.data_ptr(),
                read.data_ptr(),
                coils,
                nz,
                ny,
                nx,
                rows,
            )
            return read
        coil = (self.maps * image).view(coils * nz, ny, nx)
        return torch.matmul(lines.transform, coil).view(coils, nz, rows, nx)

    def _spread(self, lines: _ShotLines, read: torch.Tensor) -> torch.Tensor:
        """The adjoint of :meth:`_read`: rows back onto ``y``, summed over the coils."""
        from bartorch.linop._rigid import card_kernels, on_card

        coils, (nz, ny, nx), rows = self.maps.shape[0], self.grid, lines.rows.numel()
        if card_kernels(self.device) is not None:
            read = read.to(torch.complex64).contiguous()
            image = torch.empty(self.grid, dtype=torch.complex64, device=self.device)
            on_card(
                "bartorch_rows_spread",
                self.device,
                self.maps.data_ptr(),
                read.data_ptr(),
                lines.transform.data_ptr(),
                image.data_ptr(),
                coils,
                nz,
                ny,
                nx,
                rows,
            )
            return image
        coil = torch.matmul(lines.transform.mH, read.reshape(coils * nz, rows, nx))
        return torch.linalg.vecdot(self.maps, coil.view(coils, nz, ny, nx), dim=0)

    def _fold(self, lines: _ShotLines, read: torch.Tensor) -> torch.Tensor:
        """The shot's sampling along ``z``, each row's partitions read and put back."""
        from bartorch.linop._rigid import card_kernels, on_card

        coils, nz, rows, nx = read.shape
        if card_kernels(self.device) is not None and nz <= FOLD_PARTITIONS:
            read = read.contiguous()
            on_card(
                "bartorch_rows_fold",
                self.device,
                read.data_ptr(),
                lines.kernels.data_ptr(),
                coils,
                nz,
                rows,
                nx,
            )
            return read
        read = torch.fft.fft(read, dim=1, norm="ortho")
        return torch.fft.ifft(read * lines.folded, dim=1, norm="ortho")

    def _image(self, x: torch.Tensor, weight) -> torch.Tensor:
        x = x.to(device=self.device, dtype=torch.complex64).reshape(self.grid)
        return x if weight is None else x * weight

    @staticmethod
    def _back(image: torch.Tensor, weight, source) -> torch.Tensor:
        return (image if weight is None else image * weight.conj()).to(source)

    def _forward(self, shears, weight, x):
        source, x = x.device, self._image(x, weight)
        coils = self.maps.shape[0]
        kspace = torch.zeros((coils, *self.grid), dtype=torch.complex64, device=self.device)
        for lines, shear in zip(self.shots, shears, strict=True):
            if lines.rows.numel() == 0:
                continue
            read = _centred(self._read(lines, shear.apply(x)), (1, 3)) * lines.read
            kspace[:, :, lines.rows] += read
        return kspace.to(source)

    def _adjoint(self, shears, weight, y):
        source = y.device
        y = y.to(device=self.device, dtype=torch.complex64).reshape(self.maps.shape)
        image = torch.zeros(self.grid, dtype=torch.complex64, device=self.device)
        for lines, shear in zip(self.shots, shears, strict=True):
            if lines.rows.numel() == 0:
                continue
            read = _centred(y[:, :, lines.rows] * lines.read, (1, 3), inverse=True)
            image += shear.apply(self._spread(lines, read), adjoint=True)
        return self._back(image, weight, source)

    def _normal(self, shears, weight, x):
        source, x = x.device, self._image(x, weight)
        image = torch.zeros(self.grid, dtype=torch.complex64, device=self.device)
        for lines, shear in zip(self.shots, shears, strict=True):
            if lines.rows.numel() == 0:
                continue
            read = self._fold(lines, self._read(lines, shear.apply(x)))
            image += shear.apply(self._spread(lines, read), adjoint=True)
        return self._back(image, weight, source)


def shot_sense(
    maps: torch.Tensor,
    masks: torch.Tensor,
    voxel_size,
    *,
    device=None,
    moving_phase: torch.Tensor | None = None,
) -> ShotSense:
    r"""The at-rest part of the SENSE encoding of a segmented 3D acquisition, to pose per volume.

    ``shot_sense(maps, masks, voxel_size).posed(rotations, shifts)`` is the
    encoding of :class:`ShotSense`, the sensitivities fixed and the image
    moved into each shot's pose by Fourier shears. Built once per scan, it is
    posed once per volume, each pose sharing the sensitivities on the device
    and the shots' transforms.

    Parameters
    ----------
    maps : torch.Tensor
        ``(coils, z, y, x)`` coil sensitivities.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of the shifts.
    device : torch.device or str, default=None
        Where the encoding is kept and runs; ``None`` takes the maps'.
    moving_phase : torch.Tensor, default=None
        ``(z, y, x)`` complex image whose phase moves with the object rather
        than with the coils (:class:`ShotSense`).

    Returns
    -------
    ShotSense

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> voxel = (2e-3, 2e-3, 2e-3)
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> E = tools.shot_sense(maps, masks, voxel).posed()
    >>> E.ishape, E.oshape
    ((4, 8, 8), (2, 4, 8, 8))
    """
    return ShotSense(maps, masks, voxel_size, device=device, moving_phase=moving_phase)


def _central(kspace, maps, masks, image, voxel_size, fraction):
    """Restrict the acquisition to the central ``fraction`` of k-space, coarser grid, same FOV."""
    from bartorch._fourier import fft

    full = tuple(int(n) for n in maps.shape[1:])
    kept = tuple(max(2, int(round(n * fraction))) if n > 1 else 1 for n in full)
    cut = tuple(
        slice(n // 2 - m // 2, n // 2 - m // 2 + m) for n, m in zip(full, kept, strict=True)
    )
    axes = (-3, -2, -1)
    gain = math.sqrt(math.prod(full) / math.prod(kept))

    def coarse(values):
        spectrum = fft(values, axes, unitary=True)[(..., *cut)]
        return fft(spectrum.contiguous(), axes, inverse=True, unitary=True)

    voxel = tuple(v * n / m for v, n, m in zip(voxel_size, full, kept, strict=True))
    return (
        kspace[(..., *cut)].contiguous(),
        coarse(maps.to(torch.complex64)) * gain,
        masks[:, cut[0], cut[1]].contiguous(),
        coarse(image.reshape(full).to(torch.complex64)),
        voxel,
    )


def _largest_displacement(step, grid, voxel_size) -> float:
    """Largest displacement, in voxels, of any voxel of ``grid`` by pose steps ``(shots, >= 6)``."""
    voxel = torch.tensor(voxel_size, dtype=torch.float64)
    radius = float((torch.tensor(grid, dtype=torch.float64) * voxel).norm() / 2)
    turn = float(step[:, :3].norm(dim=1).max()) * radius
    shift = float(step[:, 3:6].norm(dim=1).max())
    return (turn + shift) / float(voxel.min())


def _positions(grid, voxel_size, device):
    """Position of each voxel along ``x``, ``y`` and ``z``, about the centre of the grid."""
    nz, ny, nx = grid
    vz, vy, vx = voxel_size
    return [
        (torch.arange(n, dtype=torch.float32, device=device) - n // 2) * v
        for n, v in ((nx, vx), (ny, vy), (nz, vz))
    ]


def _read_with_jacobian(transform, image, axes, rotated, lab):
    """The samples of ``image`` and their derivatives along the three turns and three shifts.

    ``transform`` reads a batch of four images: the image and the image weighted
    by its ``x``, ``y`` and ``z`` positions. Returns ``(coils, lines, x)``
    samples and their ``(coils, lines, x, 6)`` Jacobian, turns first.
    """
    weighted = torch.stack(
        [
            image,
            image * axes[0][None, None, :],
            image * axes[1][None, :, None],
            image * axes[2][:, None, None],
        ]
    )
    read = transform(weighted)
    signal, moments = read[0], read[1:].permute(1, 2, 3, 0)
    turned = rotated[None].expand_as(moments.real)
    cross = torch.linalg.cross(turned, moments.real) + 1j * torch.linalg.cross(turned, moments.imag)
    jacobian = torch.cat(
        [2j * math.pi * cross, -2j * math.pi * lab[None] * signal[..., None]], dim=-1
    )
    return signal, jacobian


def _joint(single, jacobian, owner, sizes, grid):
    """``[A, J Re]`` of the image and the real pose steps."""
    from bartorch import linop

    count = len(sizes)
    size, unknowns = math.prod(grid), 6 * (count - 1)

    def along(steps_):
        full = torch.zeros((count, 6), dtype=steps_.dtype, device=steps_.device)
        full[1:] = steps_.reshape(count - 1, 6)
        return (jacobian * full[owner][None, :, None, :]).sum(-1)

    def against(samples):
        per_line = (jacobian.conj() * samples[..., None]).sum(dim=(0, 2))
        return _per_shot(per_line, sizes)[1:].reshape(-1)

    def forward(v):
        return single(v[:size].reshape(grid)) + along(v[size:].real.to(v.dtype))

    def adjoint(y):
        return torch.cat([single.H(y).reshape(-1), against(y).real.to(y.dtype)])

    return linop.LinearOperator.from_callbacks(
        tuple(jacobian.shape[:3]), (size + unknowns,), forward, adjoint
    )


def _gradient(image: torch.Tensor, voxel_size) -> list[torch.Tensor]:
    """Spectral derivatives of a ``(z, y, x)`` image along ``x``, ``y`` and ``z``.

    Per unit of ``voxel_size``; the Nyquist frequency of an even axis is dropped.
    """
    from bartorch._fourier import fft

    derivatives = []
    for dim, size, voxel in (
        (-1, image.shape[-1], voxel_size[2]),
        (-2, image.shape[-2], voxel_size[1]),
        (-3, image.shape[-3], voxel_size[0]),
    ):
        frequency = (torch.arange(size, dtype=torch.float64, device=image.device) - size // 2) / (
            size * voxel
        )
        if size % 2 == 0:
            frequency[0] = 0.0
        view = [1, 1, 1]
        view[dim] = size
        ramp = (2j * math.pi * frequency).to(torch.complex64).view(view)
        spectrum = fft(image, (dim,), unitary=True)
        derivatives.append(
            fft(spectrum * ramp, (dim,), inverse=True, unitary=True).reshape(image.shape)
        )
    return derivatives


def _fixed_read_with_jacobian(base, image, gradient, axes, turn, move, take, owner):
    """The samples of ``image`` read by ``base`` at ``turn``, ``move``, and their pose derivatives.

    A step ``(w, e)`` poses the object at ``turn exp([w]x)`` and ``move + e``:
    the turn columns read the image's derivatives along the rotations about
    the grid's centre, ``grad x x u``, and the shift columns its gradient
    turned into the scanner frame, ``-turn grad x``.
    Returns ``(coils, lines, x)`` samples and their ``(coils, lines, x, 6)``
    Jacobian, turns first.
    """
    gx, gy, gz = gradient
    ux, uy, uz = axes[0][None, None, :], axes[1][None, :, None], axes[2][:, None, None]
    rotational = [uz * gy - uy * gz, ux * gz - uz * gx, uy * gx - ux * gy]
    posed = base.posed(turn, move)
    signal = take(posed(image))
    turns = torch.stack([take(posed(r)) for r in rotational], dim=-1)
    along = torch.stack([take(posed(-g)) for g in gradient], dim=-1)
    rotation = turn.to(along.device, torch.float32)[owner].to(torch.complex64)
    shifts = torch.einsum("lij,clxj->clxi", rotation, along)
    return signal, torch.cat([turns, shifts], dim=-1)


def estimate_rigid_motion(
    kspace: torch.Tensor,
    maps: torch.Tensor,
    masks: torch.Tensor,
    image: torch.Tensor,
    voxel_size: tuple[float, float, float],
    rotations: torch.Tensor | None = None,
    shifts: torch.Tensor | None = None,
    *,
    steps: int = 3,
    iterations: int = 40,
    lambda_: float = 1e-5,
    centre: float = 1.0,
    tolerance: float = 0.0,
    fixed_coils: bool = False,
    moving_phase: torch.Tensor | None = None,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    r"""Rigid pose of each shot of a segmented 3D acquisition relative to the first, and its image.

    Each of ``steps`` Gauss-Newton steps linearises the encoding of
    :func:`rigid_encoding` about the current poses and image and solves for
    the image and the pose steps together, by ``iterations`` conjugate
    gradients on :math:`\| A x + J \delta - y \|^2 + \lambda \| (x, \delta) \|^2`
    with :math:`J` scaled to unit columns, from the current image. Solved
    jointly, the image cannot absorb the inconsistency a pose leaves in the
    data, as it does when the two are fitted in turn. :math:`J` is in closed
    form: a turn :math:`\delta` composed after :math:`R_s` moves the rotated
    wavenumber :math:`k'` by :math:`-\delta \times k'`, so a sample's
    derivative along it is :math:`2\pi i\, k' \times \mathcal{F}[S x\, r]`,
    which one transform of the image weighted by its position :math:`r` gives
    for every shot at once; a shift multiplies a sample by
    :math:`-2\pi i\, k`. The normal chains the transforms rather than
    applying the encoding's Toeplitz normal, whose gridding error biases the
    poses of a thin slab by a few hundredths of a voxel. The first shot stays
    at rest. Data are scaled to a
    peak of one for the solve. With ``centre`` below one, the fit runs on the
    central fraction of k-space along each axis, on the coarser grid of the
    same field of view, the maps and the starting image resampled onto it.
    The steps stop early once two successive steps each move no voxel of the
    grid by more than ``tolerance`` voxels.

    With ``fixed_coils``, the shots are read under :class:`ShotSense`, the
    head turning inside sensitivities that stay where they are, and the
    Jacobian is that of :func:`estimate_shot_poses` with fixed coils: the
    image and the per-shot poses of the first shot's frame estimated
    together on data consistency, as motion-compensated SENSE of segmented
    3D EPI does it (Chen, Wu and Chiew, Magn Reson Med 2024).

    At high acceleration the joint system is ill-conditioned and the
    conjugate gradients of a step are truncated well short of its solution,
    so each step recovers a fraction of the remaining pose and the recovered
    fraction grows with the total number of iterations rather than with the
    number of steps; a fixed small number of steps stops short, and a
    ``tolerance`` with ``steps`` as an upper bound runs until the poses
    settle. Two steps rather than one, unlike :func:`estimate_shot_poses`:
    from an image solved at the starting poses the first step is small
    however far the poses are from the solution, and truncated steps
    alternate between short and long.

    Parameters
    ----------
    kspace, maps : torch.Tensor
        ``(coils, z, y, x)`` centred k-space and coil maps.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed.
    image : torch.Tensor
        ``(z, y, x)`` complex starting image, in the first shot's pose.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of the shifts.
    rotations, shifts : torch.Tensor, default=None
        ``(shots, 3, 3)`` and ``(shots, 3)`` starting poses, as
        :func:`rigid_encoding` takes them; ``None`` starts at rest.
    steps : int, default=3
        Gauss-Newton steps, at most.
    iterations : int, default=40
        Conjugate-gradient iterations of each step.
    lambda_ : float, default=1e-5
        Tikhonov weight of the joint solve, on the image and on the scaled
        pose steps alike; a larger weight damps the pose steps enough to
        stall them.
    centre : float, default=1.0
        Fraction of k-space, along each axis, the fit reads.
    tolerance : float, default=0.0
        Largest displacement of a voxel by each of two successive steps, in
        voxels of the fit's grid, below which the steps stop; ``0`` runs
        every step.
    fixed_coils : bool, default=False
        Read the shots with the sensitivities at rest (:class:`ShotSense`)
        rather than moving with the head (:func:`rigid_encoding`).
    moving_phase : torch.Tensor, default=None
        ``(z, y, x)`` complex image whose phase moves with the head rather
        than with the coils, as :func:`shot_sense` takes it; only with
        ``fixed_coils``. The starting and returned images exclude it.
    device : torch.device or str, default=None
        Where the transforms run.

    Returns
    -------
    rotations : torch.Tensor
        ``(shots, 3, 3)`` float64 rotation matrices.
    shifts : torch.Tensor
        ``(shots, 3)`` float64 displacements.
    image : torch.Tensor
        ``(z, y, x)`` image of the last step, on the grid the fit ran on, on
        the device of ``image``.
    residual : float
        ``||A x - M y|| / ||M y||`` of that image under the returned poses.

    Raises
    ------
    ValueError
        If ``moving_phase`` is given without ``fixed_coils``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> voxel = (2e-3, 2e-3, 2e-3)
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> kspace = tools.rigid_encoding(maps, masks, voxel)(image)
    >>> turns, shifts, solved, residual = tools.estimate_rigid_motion(
    ...     kspace, maps, masks, image, voxel, steps=1, iterations=5
    ... )
    >>> solved.shape
    torch.Size([4, 8, 8])
    """
    from bartorch import linop, optim

    if moving_phase is not None and not fixed_coils:
        raise ValueError("a moving phase is only read with fixed coils")
    if centre < 1.0:
        if moving_phase is not None:
            _, moving_phase, *_ = _central(
                kspace,
                moving_phase.reshape(1, *maps.shape[1:]),
                masks,
                image,
                voxel_size,
                centre,
            )
            moving_phase = moving_phase[0]
        kspace, maps, masks, image, voxel_size = _central(
            kspace, maps, masks, image, voxel_size, centre
        )
    grid = tuple(int(n) for n in maps.shape[1:])
    shot, partition, line = _lines(masks)
    count = int(masks.shape[0])
    turn, move = _poses(count, rotations, shifts)
    wavenumbers = _wavenumbers(partition, line, grid, voxel_size)
    on = torch.device(device) if device is not None else maps.device
    home = image.device
    maps = maps.to(on, torch.complex64)
    data = kspace.to(on)[:, partition.to(on), line.to(on)].to(torch.complex64)
    scale = float(data.abs().max()) or 1.0
    data = data / scale
    image = image.reshape(grid).to(on, torch.complex64) / scale
    axes = _positions(grid, voxel_size, on)
    owner = shot.to(on)
    sizes = torch.bincount(shot, minlength=count).tolist()
    lab = wavenumbers.to(on, torch.float32)
    size, unknowns = math.prod(grid), 6 * (count - 1)
    phase = None
    if fixed_coils:
        base = shot_sense(maps, masks, voxel_size, device=on, moving_phase=moving_phase)
        if base.phase is not None:
            phase = base.phase.reshape(grid).to(on, torch.complex64)
            image = image * phase
            base.phase = None
        rows = (partition.to(on), line.to(on))

        def take(kspace_):
            return kspace_[:, rows[0], rows[1]]

        def fixed_single():
            posed = base.posed(turn, move)

            def forward(x):
                return take(posed(x.reshape(grid)))

            def adjoint(y):
                full = torch.zeros((maps.shape[0], *grid), dtype=torch.complex64, device=y.device)
                full[:, rows[0], rows[1]] = y
                return posed.H(full)

            return linop.LinearOperator.from_callbacks(tuple(data.shape), grid, forward, adjoint)

    def reads(batch):
        traj, rotated, phase = _sampling(wavenumbers, shot, turn, move, grid, voxel_size)
        operator = linop.NoncartesianSense(
            maps,
            grid if batch is None else (batch, *grid),
            traj=traj.to(on),
            weights=phase.to(on),
            toeplitz=False,
            device=device,
        )
        return operator, rotated.to(on, torch.float32)

    settled = 0
    for _ in range(steps):
        if fixed_coils:
            _, jacobian = _fixed_read_with_jacobian(
                base, image, _gradient(image, voxel_size), axes, turn, move, take, owner
            )
        else:
            transform, rotated = reads(4)
            _, jacobian = _read_with_jacobian(transform, image, axes, rotated, lab)
        norms = _per_shot(jacobian.abs().square().sum(dim=(0, 2)), sizes)
        norms = norms.sqrt().clamp_min(1e-30)
        jacobian = jacobian / norms[owner][None, :, None, :]
        single = fixed_single() if fixed_coils else reads(None)[0]
        joint = _joint(single, jacobian, owner, sizes, grid)
        start = torch.cat([image.reshape(-1), torch.zeros(unknowns, dtype=image.dtype, device=on)])
        solved = optim.CG(lambda_=lambda_, maxiter=iterations)(data, joint, x0=start)
        image = solved[:size].reshape(grid).to(on)
        step = (solved[size:].real.reshape(count - 1, 6) / norms[1:]).double().cpu()
        turn[1:] = turn[1:] @ torch.linalg.matrix_exp(_skew(step[:, :3]))
        move[1:] = move[1:] + step[:, 3:]
        settled = settled + 1 if _largest_displacement(step, grid, voxel_size) < tolerance else 0
        if settled == 2:
            break
    single = fixed_single() if fixed_coils else reads(None)[0]
    error = single(image) - data
    residual = float(error.norm() / data.norm().clamp_min(1e-30))
    if phase is not None:
        image = image * phase.conj()
    return turn, move, (image * scale).to(home), residual


def estimate_shot_poses(
    kspace: torch.Tensor,
    maps: torch.Tensor,
    masks: torch.Tensor,
    template: torch.Tensor,
    voxel_size: tuple[float, float, float],
    rotations: torch.Tensor | None = None,
    shifts: torch.Tensor | None = None,
    *,
    steps: int = 5,
    damping: float = 1e-3,
    centre: float = 1.0,
    tolerance: float = 0.0,
    fixed_coils: bool = False,
    moving_phase: torch.Tensor | None = None,
    device=None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    r"""Rigid pose of each shot of a segmented 3D acquisition against a reference image.

    Each shot's lines are fitted, under :func:`rigid_encoding`, as the
    ``template`` in that shot's pose times a complex gain of the shot, by
    ``steps`` Gauss-Newton steps on the six pose parameters and the gain of
    each shot, with the closed-form Jacobian of :func:`estimate_rigid_motion`,
    from gains solved in closed form at the starting poses. The image is held, so the
    poses are determined by the data of each shot alone, as SAMER fits them
    against a scout (Polak et al., Magn Reson Med 2022); a joint fit of an
    undersampled image and its poses is not, since the image absorbs what a
    pose leaves in the data. The poses are relative to the template's, every
    shot included, so images solved in them share the template's pose. The
    template is an image of the same contrast at the resolution of the fit: a
    fully sampled reference volume, or the previous corrected volume of a
    series. Each step solves one ``8 x 8`` system per shot, with Marquardt
    damping ``damping`` times its diagonal. With
    ``centre`` below one, the fit runs on the central fraction of k-space
    along each axis, on the coarser grid of the same field of view. The
    steps stop early once no shot's step moves any voxel of the grid by
    more than ``tolerance`` voxels.

    With ``fixed_coils``, the shots are read under :class:`ShotSense`, the
    head turning inside sensitivities that stay where they are, as in a
    receive array fixed to the scanner, and the Jacobian is that of the
    turned image read through them. A head moved in fixed coils, fitted with
    the coils moving, reads a fraction of its turn and shift wherever the
    sensitivities vary across the head.

    Parameters
    ----------
    kspace, maps : torch.Tensor
        ``(coils, z, y, x)`` centred k-space and coil maps.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed.
    template : torch.Tensor
        ``(z, y, x)`` complex reference image.
    voxel_size : tuple of float
        ``(z, y, x)`` voxel size, in the length unit of the shifts.
    rotations, shifts : torch.Tensor, default=None
        ``(shots, 3, 3)`` and ``(shots, 3)`` starting poses, as
        :func:`rigid_encoding` takes them; ``None`` starts at rest.
    steps : int, default=5
        Gauss-Newton steps.
    damping : float, default=1e-3
        Marquardt damping, a fraction of the curvature along each pose
        parameter of each shot.
    centre : float, default=1.0
        Fraction of k-space, along each axis, the fit reads.
    tolerance : float, default=0.0
        Largest displacement of a voxel by a step, in voxels of the fit's
        grid, below which the steps stop; ``0`` runs every step.
    fixed_coils : bool, default=False
        Read the shots with the sensitivities at rest (:class:`ShotSense`)
        rather than moving with the head (:func:`rigid_encoding`).
    moving_phase : torch.Tensor, default=None
        ``(z, y, x)`` complex image whose phase moves with the head rather
        than with the coils, as :func:`shot_sense` takes it; only with
        ``fixed_coils``.
    device : torch.device or str, default=None
        Where the transforms run.

    Returns
    -------
    rotations : torch.Tensor
        ``(shots, 3, 3)`` float64 rotation matrices.
    shifts : torch.Tensor
        ``(shots, 3)`` float64 displacements.
    residual : float
        ``||g A x - M y|| / ||M y||`` of the template under the returned poses
        and gains.

    Raises
    ------
    ValueError
        If ``moving_phase`` is given without ``fixed_coils``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> voxel = (2e-3, 2e-3, 2e-3)
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> kspace = tools.rigid_encoding(maps, masks, voxel)(image)
    >>> poses = tools.estimate_shot_poses(kspace, maps, masks, image, voxel, steps=1)
    >>> turns, shifts, residual = poses
    >>> turns.shape, shifts.shape
    (torch.Size([2, 3, 3]), torch.Size([2, 3]))
    """
    from bartorch import linop

    if moving_phase is not None and not fixed_coils:
        raise ValueError("a moving phase is only read with fixed coils")
    if centre < 1.0:
        if moving_phase is not None:
            _, moving_phase, *_ = _central(
                kspace,
                moving_phase.reshape(1, *maps.shape[1:]),
                masks,
                template,
                voxel_size,
                centre,
            )
            moving_phase = moving_phase[0]
        kspace, maps, masks, template, voxel_size = _central(
            kspace, maps, masks, template, voxel_size, centre
        )
    grid = tuple(int(n) for n in maps.shape[1:])
    shot, partition, line = _lines(masks)
    count = int(masks.shape[0])
    turn, move = _poses(count, rotations, shifts)
    wavenumbers = _wavenumbers(partition, line, grid, voxel_size)
    on = torch.device(device) if device is not None else maps.device
    maps = maps.to(on, torch.complex64)
    data = kspace.to(on)[:, partition.to(on), line.to(on)].to(torch.complex64)
    scale = float(data.abs().max()) or 1.0
    data = data / scale
    image = template.reshape(grid).to(on, torch.complex64)
    image = image / (float(image.abs().max()) or 1.0)
    axes = _positions(grid, voxel_size, on)
    owner = shot.to(on)
    sizes = torch.bincount(shot, minlength=count).tolist()
    lab = wavenumbers.to(on, torch.float32)

    if fixed_coils:
        base = shot_sense(maps, masks, voxel_size, device=on, moving_phase=moving_phase)
        if base.phase is not None:
            image = image * base.phase
            base.phase = None
        gradient = _gradient(image, voxel_size)
        rows = (partition.to(on), line.to(on))

        def take(kspace):
            return kspace[:, rows[0], rows[1]]

    def read():
        if fixed_coils:
            return _fixed_read_with_jacobian(base, image, gradient, axes, turn, move, take, owner)
        traj, rotated, phase = _sampling(wavenumbers, shot, turn, move, grid, voxel_size)
        transform = linop.NoncartesianSense(
            maps, (4, *grid), traj=traj.to(on), weights=phase.to(on), toeplitz=False, device=device
        )
        return _read_with_jacobian(transform, image, axes, rotated.to(on, torch.float32), lab)

    def per_shot(values):
        return _per_shot(values.sum(dim=(0, 2)), sizes)

    signal, jacobian = read()
    gain = (
        per_shot((signal.conj() * data).to(torch.complex128))
        / per_shot(signal.abs().square().double()).clamp_min(1e-30)
    ).to(torch.complex64)
    for _ in range(steps):
        scaled = gain[owner][None, :, None]
        columns = torch.cat(
            [jacobian * scaled[..., None], signal[..., None], 1j * signal[..., None]], dim=-1
        )
        error = data - signal * scaled
        curvature = _per_shot(
            torch.einsum("clxi,clxj->lij", columns.conj(), columns).real.double(), sizes
        )
        slope = _per_shot(torch.einsum("clxi,clx->li", columns.conj(), error).real.double(), sizes)
        curvature, slope = curvature.cpu(), slope.cpu()
        level = torch.diagonal(curvature, dim1=-2, dim2=-1).clamp_min(1e-30)
        step = torch.linalg.solve(curvature + damping * torch.diag_embed(level), slope)
        turn = turn @ torch.linalg.matrix_exp(_skew(step[:, :3]))
        move = move + step[:, 3:6]
        gain = gain + torch.complex(step[:, 6], step[:, 7]).to(on, torch.complex64)
        signal, jacobian = read()
        if _largest_displacement(step, grid, voxel_size) < tolerance:
            break
    error = signal * gain[owner][None, :, None] - data
    residual = float(error.norm() / data.norm().clamp_min(1e-30))
    return turn, move, residual
