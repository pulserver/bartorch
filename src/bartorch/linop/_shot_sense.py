"""Reusable SENSE geometry for rigid shot motion."""

from __future__ import annotations

import torch

__all__ = ["ShotSense"]


class ShotSense:
    """Segmented 3D SENSE encoding model, bound to poses via posed().

    Maps are (coils, z, y, x), masks are (shots, z, y), and voxel sizes
    are (z, y, x) in the same length units as the translations.
    Scanner-fixed coils use image-domain Fourier shears; object-fixed
    coils use rotated non-Cartesian coordinates and translation phases.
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
        """Construct an encoding for rotations and translations in (x, y, z) order."""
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
