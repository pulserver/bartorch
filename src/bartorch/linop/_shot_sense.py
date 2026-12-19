"""Reusable SENSE geometry for rigid shot motion."""

from __future__ import annotations

import torch

__all__ = ["ShotSense"]


class ShotSense:
    r"""Rigid-motion-aware SENSE encoding for segmented 3D Cartesian acquisitions.

    Each shot acquires a disjoint set of phase-encoding lines at a distinct
    rigid pose. For scanner-fixed receive coils, the forward model is
    :math:`A_s = M_s F S T_s`, where :math:`M_s` is the shot sampling mask,
    :math:`F` the centred Cartesian Fourier transform, :math:`S` the stationary
    coil sensitivity maps and :math:`T_s` the rigid image transform
    (:class:`~bartorch.linop.RigidTransform`).

    For object-fixed coils, the sensitivity-weighted image is transformed
    instead. The acquired samples are evaluated by NUFFT at rotated
    k-space coordinates, with a linear phase for the translation. This is
    an approximation for stationary receive arrays.

    Parameters
    ----------
    maps : torch.Tensor
        Complex coil sensitivity maps of shape ``(coils, z, y, x)``.
    masks : torch.Tensor
        Boolean sampling masks of shape ``(shots, z, y)``. Each phase-encoding
        line may belong to at most one shot.
    voxel_size : tuple of float
        Voxel sizes in ``(z, y, x)`` order, in the same length units as the
        translations passed to :meth:`posed`.
    coil_frame : {"scanner", "object"}, default="scanner"
        Coordinate frame of the coil maps. Use "scanner" for stationary
        receive arrays and "object" for maps rotating and translating with
        the anatomy.
    moving_phase : torch.Tensor, default=None
        Complex ``(z, y, x)`` image specifying a phase component that moves
        with the object. Scanner-fixed coils only; see Notes.
    toeplitz : bool or None, default=False
        Object-fixed coils only. True uses Toeplitz convolution; False uses
        forward and adjoint transforms. None selects Toeplitz on the CUDA
        octet backend when available.
    device : torch.device or str, default=None
        Device for encoding construction and computation; defaults to the
        coil-map device.

    Raises
    ------
    ValueError
        If the coil frame is unsupported, the maps and masks do not have
        matching 3D geometry, a line belongs to multiple shots, or a
        parameter is specified for the wrong coil frame.

    Notes
    -----
    For scanner-fixed coils, shot sampling and sensitivity data are reused
    across calls to :meth:`posed`; only the pose-dependent transforms are
    reconstructed for each volume. The partial Fourier transform along y
    evaluates only the acquired rows; the z transform is evaluated in full.

    If ``moving_phase`` is specified, its unit-magnitude phase factor is
    multiplied into the moving image and its conjugate is removed from the
    stationary coil maps. At zero motion the original encoding is preserved.
    Zero-valued voxels use a phase factor of one.

    For object-fixed coils, the unit-magnitude translation phase cancels in
    the normal operator. Toeplitz convolution uses the point spread function
    of the rotated sampling trajectory and requires an initial PSF
    construction and is most useful for repeated normal-operator evaluations
    with fixed poses.

    Examples
    --------
    >>> import torch
    >>> from bartorch.linop import ShotSense
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64)
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, ::2], masks[1, :, 1::2] = True, True
    >>> encoding = ShotSense(maps, masks, (0.002,) * 3)
    >>> tuple(encoding.posed().ishape)
    (4, 8, 8)
    """

    def __init__(
        self,
        maps,
        masks,
        voxel_size,
        *,
        coil_frame="scanner",
        moving_phase=None,
        toeplitz=False,
        device=None,
    ):
        from bartorch.tools._motion._shots import _lines

        if coil_frame not in ("scanner", "object"):
            raise ValueError("coil_frame must be scanner or object")
        if coil_frame == "scanner" and toeplitz is not False:
            raise ValueError("Toeplitz selection applies only to object-fixed coils")
        if coil_frame == "object" and moving_phase is not None:
            raise ValueError("moving_phase applies only to scanner-fixed coils")
        self.device = torch.device(device) if device is not None else maps.device
        self.maps = maps.to(self.device, torch.complex64)
        self.masks = masks.to(device="cpu", dtype=torch.bool)
        _lines(self.masks)
        if self.maps.ndim != 4 or tuple(self.masks.shape[1:]) != tuple(self.maps.shape[1:3]):
            raise ValueError("maps and masks must have matching 3D shot geometry")
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.coil_frame = coil_frame
        self.moving_phase = moving_phase
        self.toeplitz = toeplitz
        self._scanner = None

    def posed(self, rotations=None, shifts=None, phase=None):
        """Construct the linear encoding operator for one set of shot poses.

        Rotations act about the centre of the image grid. Translations and
        rotation coordinates are in physical (x, y, z) order, rather than
        tensor (z, y, x) order.

        Parameters
        ----------
        rotations : torch.Tensor, default=None
            Rotation matrices of shape ``(shots, 3, 3)`` acting on (x, y, z)
            column vectors. None uses the identity for every shot.
        shifts : torch.Tensor, default=None
            Translations of shape ``(shots, 3)`` in (x, y, z) order, in the
            same length units as ``voxel_size``. None uses zero translations.
        phase : torch.Tensor, default=None
            Complex image factor of shape ``(z, y, x)`` multiplied into the
            reference image before encoding. None omits this factor.

        Returns
        -------
        LinearOperator
            Operator from the reference image ``(z, y, x)`` to centred k-space
            ``(coils, z, y, x)``, with zeros on unacquired lines.

        Examples
        --------
        >>> import torch
        >>> from bartorch.linop import ShotSense
        >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64)
        >>> masks = torch.ones(1, 4, 8, dtype=torch.bool)
        >>> encoding = ShotSense(maps, masks, (0.002,) * 3)
        >>> encoding.posed().oshape
        (2, 4, 8, 8)
        """
        from bartorch.linop import Diagonal
        from bartorch.tools._motion._shots import ShotSense as _ScannerShotSense
        from bartorch.tools._motion._shots import rigid_encoding

        if self.coil_frame == "scanner":
            if self._scanner is None:
                self._scanner = _ScannerShotSense(
                    self.maps,
                    self.masks,
                    self.voxel_size,
                    device=self.device,
                    moving_phase=self.moving_phase,
                )
            return self._scanner.posed(rotations, shifts, phase=phase)
        encoding = rigid_encoding(
            self.maps,
            self.masks,
            self.voxel_size,
            rotations,
            shifts,
            toeplitz=self.toeplitz,
            device=self.device,
        )
        if phase is not None:
            encoding = encoding @ Diagonal(phase.to(self.device), tuple(self.maps.shape[1:]))
        return encoding
