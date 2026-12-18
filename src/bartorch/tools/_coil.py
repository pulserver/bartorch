"""Reusable coil calibration and channel projections."""

from __future__ import annotations

import math

import numpy as np
import torch

from bartorch._fourier import fft
from bartorch.tools._calib import cc, ccapply, ccregrid, rovir, rovir_fov, whiten

__all__ = ["CoilCompression", "NoiseWhitening", "ROViR"]


class NoiseWhitening:
    """Noise covariance calibration, with optional dwell-time scaling.

    Noise samples are coil-first. Dwell times are in microseconds.
    The matrix acts on the coil vector from the left.

    Parameters
    ----------
    noise : array_like
        Coil-first noise samples.
    dwell_us : float or None, default=None
        Noise readout dwell in microseconds.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import NoiseWhitening
    >>> noise = torch.randn(4, 128, dtype=torch.complex64)
    >>> whitening = NoiseWhitening(noise)
    >>> whitening(noise).shape
    torch.Size([4, 128])
    """

    def __init__(self, noise, dwell_us=None):
        noise = torch.as_tensor(noise)
        coils = noise.shape[0]
        noise = noise.reshape(coils, 1, 1, -1).contiguous()
        if noise.shape[-1] <= coils:
            raise ValueError("noise calibration requires more samples than channels")
        _, matrix = whiten(noise[..., :1], noise, return_matrix=True)
        self.matrix = matrix.reshape(coils, coils)
        self.dwell_us = dwell_us or None

    @classmethod
    def from_matrix(cls, matrix, dwell_us=None):
        """Restore a fitted coil-by-coil whitening matrix.

        Parameters
        ----------
        matrix : array_like
            Square whitening matrix acting on coil vectors.
        dwell_us : float or None, default=None
            Calibration dwell in microseconds.

        Returns
        -------
        NoiseWhitening
            Restored calibration.
        """
        obj = cls.__new__(cls)
        obj.matrix = torch.as_tensor(matrix)
        if obj.matrix.ndim != 2 or obj.matrix.shape[0] != obj.matrix.shape[1]:
            raise ValueError("whitening matrix must be square")
        obj.dwell_us = dwell_us or None
        return obj

    def __call__(self, data, dwell_us=None):
        """Whiten coil-first data, scaling for the acquisition dwell if known."""
        data = torch.as_tensor(data)
        coils = self.matrix.shape[0]
        if data.shape[0] != coils:
            raise ValueError(
                f"a readout of {data.shape[0]} channels cannot be whitened by a matrix of {coils}"
            )
        scale = math.sqrt(dwell_us / self.dwell_us) if dwell_us and self.dwell_us else 1.0
        matrix = (scale * self.matrix).to(device=data.device, dtype=data.dtype)
        return (matrix @ data.reshape(coils, -1)).reshape(data.shape)


class CoilCompression:
    """Calibrated SVD, ESPIRiT or geometric coil compression.

    Calibration is coil-first; geometric calibration has readout along the
    last axis. The fitted projection acts directly on coil vectors, or
    positionwise in readout hybrid space for geometric compression.

    Parameters
    ----------
    calibration : array_like
        Coil-first calibration k-space.
    channels : int
        Number of virtual coils.
    method : str, default='svd'
        SVD, geometric or ESPIRiT compression.
    fov_mm : float or None, default=None
        Readout field of view in millimetres for regridding.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import CoilCompression
    >>> calibration = torch.randn(4, 16, 24, dtype=torch.complex64)
    >>> model = CoilCompression(calibration, 2)
    >>> model(calibration).shape
    torch.Size([2, 16, 24])
    """

    def __init__(self, calibration, channels, method="svd", fov_mm=None):
        calibration = torch.as_tensor(calibration).contiguous()
        coils = calibration.shape[0]
        if not 1 <= channels <= coils:
            raise ValueError(f"cannot keep {channels} virtual channels of {coils}")
        if method not in ("svd", "geometric", "espirit"):
            raise ValueError("method must be svd, geometric or espirit")
        self.method = method
        self.fov_mm = fov_mm
        self.channels = channels
        if method == "geometric":
            columns = calibration.shape[-1]
            calibration = calibration.reshape(coils, 1, -1, columns)
            matrix = cc(calibration, channels=channels, matrix=True, all_data=True, geometric=True)
            identity = torch.eye(coils, dtype=calibration.dtype, device=calibration.device)
            probes = identity[:, None, :, None].expand(coils, 1, coils, columns).contiguous()
            applied = ccapply(
                fft(probes, -1, unitary=True), matrix, channels=channels, geometric=True
            )
            self.projection = (
                fft(applied, -1, inverse=True, unitary=True)[:, 0].permute(2, 0, 1).contiguous()
            )
            self.bart_matrix = None
        elif method == "svd":
            matrix = cc(
                calibration.reshape(coils, -1, 1, 1),
                channels=channels,
                matrix=True,
                all_data=True,
                svd=True,
            )
            self.bart_matrix = matrix.reshape(coils, coils)
            self.projection = self.bart_matrix[:channels].conj()
        else:
            # ESPIRiT compression uses BART's position-dependent projection.
            calibration = calibration.reshape(coils, 1, -1, calibration.shape[-1])
            self.bart_matrix = cc(
                calibration, channels=channels, matrix=True, all_data=True, espirit=True
            )
            self.projection = None
        self._devices = {}
        self._grids = {}

    @classmethod
    def from_projection(cls, projection, *, fov_mm=None):
        """Restore a direct (virtual, physical) or (x, virtual, physical) projection.

        Parameters
        ----------
        projection : array_like
            Virtual-by-physical projection, optionally with a leading readout axis.
        fov_mm : float or None, default=None
            Readout field of view in millimetres.

        Returns
        -------
        CoilCompression
            Restored projection.
        """
        obj = cls.__new__(cls)
        obj.projection = torch.as_tensor(projection)
        if obj.projection.ndim not in (2, 3):
            raise ValueError("projection must be (virtual, physical) or (x, virtual, physical)")
        obj.method = "geometric" if obj.projection.ndim == 3 else "svd"
        obj.channels = obj.projection.shape[-2]
        obj.fov_mm = fov_mm
        obj.bart_matrix = None
        obj._devices = {}
        obj._grids = {}
        return obj

    @classmethod
    def from_bart_matrix(cls, matrix, channels):
        """Restore an SVD or ROViR matrix in BART's conjugated row convention.

        Parameters
        ----------
        matrix : array_like
            Square BART compression matrix.
        channels : int
            Number of rows to retain.

        Returns
        -------
        CoilCompression
            Restored compression.
        """
        matrix = torch.as_tensor(matrix)
        square = matrix.reshape(matrix.shape[0], matrix.shape[1])
        if square.shape[0] != square.shape[1] or not 1 <= channels <= square.shape[0]:
            raise ValueError("invalid BART compression matrix or virtual channel count")
        obj = cls.from_projection(square[:channels].conj())
        obj.bart_matrix = square
        return obj

    def _projection_on(self, data):
        key = (data.device, data.dtype)
        if key not in self._devices:
            self._devices[key] = self.projection.to(device=data.device, dtype=data.dtype)
        return self._devices[key]

    def apply_maps(self, maps):
        """Project coil-first image-space maps onto the fitted virtual channels.

        Parameters
        ----------
        maps : array_like
            Coil-first sensitivity maps on the calibrated grid.

        Returns
        -------
        torch.Tensor
            Virtual-coil maps.
        """
        maps = torch.as_tensor(maps)
        if self.projection is None:
            raise ValueError("ESPIRiT compression requires k-space application")
        projection = self._projection_on(maps)
        if maps.shape[0] != projection.shape[-1]:
            raise ValueError("coil count does not match the compression calibration")
        if projection.ndim == 2:
            return (projection @ maps.reshape(maps.shape[0], -1)).reshape(
                self.channels, *maps.shape[1:]
            )
        if maps.shape[-1] != projection.shape[0]:
            raise ValueError("map readout grid does not match the geometric calibration")
        return torch.einsum("xvc,c...x->v...x", projection, maps)

    def __call__(self, data):
        """Compress coil-first k-space on its Cartesian readout grid."""
        data = torch.as_tensor(data)
        if self.method == "espirit":
            return ccapply(
                data, self.bart_matrix.to(data.device), channels=self.channels, espirit=True
            )
        if self.method == "svd":
            return self.apply_maps(data)
        return fft(self.apply_maps(fft(data, -1, inverse=True, unitary=True)), -1, unitary=True)

    def apply_readouts(self, data, *, matrix=None, reverse=False, on_grid=False):
        """Compress (..., coils, samples) readouts, optionally on a ramp grid.

        Matrix has shape (samples, grid), acting from the right. Reversed
        grids are flipped in the hybrid transform; the output stays on the
        original samples unless on_grid is true.

        Parameters
        ----------
        data : array_like
            Readouts with final coil and sample axes.
        matrix : torch.Tensor, default=None
            Ramp resampling matrix acting from the right.
        reverse : bool, default=False
            Reversed readout order.
        on_grid : bool, default=False
            Return readouts on the resampled grid.

        Returns
        -------
        torch.Tensor
            Compressed readouts.
        """
        data = torch.as_tensor(data)
        if self.method != "geometric":
            if self.projection is None:
                raise ValueError("ESPIRiT compression requires k-space application")
            return self._projection_on(data) @ data
        columns = self.projection.shape[0]
        length = data.shape[-1] if matrix is None else matrix.shape[-1]
        if length != columns:
            raise ValueError(
                f"a readout of {length} grid points cannot be projected onto "
                f"a geometric basis of {columns}"
            )
        key = (id(matrix), bool(reverse), bool(on_grid), data.device, data.dtype)
        held = self._grids.get(key)
        if held is None or held[0] is not matrix:
            if len(self._grids) >= 64:
                self._grids.clear()
            identity = torch.eye(columns, dtype=torch.complex64)
            to_image = fft(
                identity.flip(0) if reverse else identity, -1, inverse=True, unitary=True
            )
            to_kspace = fft(identity, -1, unitary=True)
            if reverse:
                to_kspace = to_kspace.flip(-1)
            if matrix is not None:
                m = torch.as_tensor(matrix).cpu()
                to_image = m.to(torch.complex64) @ to_image
                if not on_grid:
                    inverse = np.linalg.pinv(m.numpy()).astype(np.complex64)
                    to_kspace = to_kspace @ torch.from_numpy(inverse)
            held = (
                matrix,
                to_image.to(data.device, data.dtype),
                to_kspace.to(data.device, data.dtype),
            )
            self._grids[key] = held
        _, into, out_of = held
        hybrid = data @ into
        return torch.einsum("xvc,...cx->...vx", self._projection_on(data), hybrid) @ out_of

    def regrid(self, columns, fov_mm):
        """Interpolate and reorthonormalize a geometric calibration on a new grid.

        Parameters
        ----------
        columns : int
            Target readout grid size.
        fov_mm : float
            Target readout field of view in millimetres.

        Returns
        -------
        CoilCompression
            Regridded geometric compression.
        """
        if self.method != "geometric" or self.fov_mm is None:
            raise ValueError("regridding requires a geometric calibration with a field of view")
        return CoilCompression.from_projection(
            ccregrid(self.projection, self.fov_mm, columns, fov_mm), fov_mm=fov_mm
        )


class ROViR(CoilCompression):  # noqa: N801
    """Region-optimized virtual coils from desired and interference regions.

    Inputs hold coil images masked to each respective region.

    Parameters
    ----------
    wanted : torch.Tensor
        Desired-region coil images.
    interference : torch.Tensor
        Interference-region coil images.
    channels : int
        Number of virtual coils.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import ROViR
    >>> model = ROViR.from_projection(torch.eye(4, dtype=torch.complex64)[:2])
    >>> model.channels
    2
    """

    def __init__(self, wanted, interference, channels):
        matrix = rovir(wanted, interference)
        restored = CoilCompression.from_bart_matrix(matrix, channels)
        self.__dict__.update(restored.__dict__)

    @classmethod
    def from_noncartesian(cls, kspace, trajectory, channels, **options):
        """Calibrate ROViR from centre-out samples for nominal-FOV rejection.

        Parameters
        ----------
        kspace : torch.Tensor
            Coil-first centre-out samples.
        trajectory : torch.Tensor
            Non-Cartesian sample coordinates.
        channels : int
            Number of virtual coils.
        options : dict
            Calibration grid, extent, iterations and energy-reporting options.

        Returns
        -------
        ROViR
            Calibrated region-optimized virtual coils.
        """
        matrix = rovir_fov(kspace, trajectory, coils=channels, **options)
        if isinstance(matrix, tuple):
            matrix, energy = matrix
        else:
            energy = None
        obj = cls.from_bart_matrix(matrix, channels)
        obj.energy = energy
        return obj
