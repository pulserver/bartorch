"""Rigid motion: from navigators, and between the shots of a segmented acquisition.

Registration is SimpleITK's, imported when a registration runs.
"""

from __future__ import annotations

from bartorch.tools._motion._navigator import reconstruct_navigator
from bartorch.tools._motion._registration import (
    NavigatorMotionTracker,
    RigidMotionEKF,
    RigidMotionEstimate,
    RigidRegistration,
)
from bartorch.tools._motion._shots import (
    RigidMotionFit,
    ShotPoseFit,
)
from bartorch.tools._motion._shots import estimate_rigid_motion as _estimate_rigid_motion
from bartorch.tools._motion._shots import estimate_shot_poses as _estimate_shot_poses

__all__ = [
    "NavigatorMotionTracker",
    "RigidMotionEKF",
    "RigidMotionEstimate",
    "RigidMotionFit",
    "RigidRegistration",
    "ShotPoseFit",
    "estimate_rigid_motion",
    "estimate_shot_poses",
    "reconstruct_navigator",
]


def estimate_rigid_motion(kspace, model, image, rotations=None, shifts=None, **options):
    """Jointly fit the reference image and relative shot poses using a ShotSense model.

    Parameters
    ----------
    kspace : torch.Tensor
        Measured coil k-space.
    model : :class:`~bartorch.linop.ShotSense`
        Calibrated segmented SENSE geometry.
    image : torch.Tensor
        Initial image.
    rotations : torch.Tensor, default=None
        Starting shot rotation matrices, one 3 by 3 matrix per shot.
    shifts : torch.Tensor, default=None
        Starting shot translations in physical units.
    options : dict
        Fit steps, convergence tolerance and regularization options.

    Returns
    -------
    RigidMotionFit
        Estimated poses and fit residuals.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, ::2], masks[1, :, 1::2] = True, True
    >>> model = linop.ShotSense(maps, masks, (0.002,) * 3, coil_frame="object")
    >>> kspace = model.posed()(image)
    >>> fit = tools.estimate_rigid_motion(kspace, model, image, steps=1, iterations=2)
    >>> fit.rotations.shape
    torch.Size([2, 3, 3])
    """
    return _estimate_rigid_motion(
        kspace,
        model.maps,
        model.masks,
        image,
        model.voxel_size,
        rotations,
        shifts,
        fixed_coils=model.coil_frame == "scanner",
        moving_phase=model.moving_phase,
        device=model.device,
        **options,
    )


def estimate_shot_poses(kspace, model, reference, rotations=None, shifts=None, **options):
    """Fit relative shot poses against a fixed reference using a ShotSense model.

    Parameters
    ----------
    kspace : torch.Tensor
        Measured coil k-space.
    model : :class:`~bartorch.linop.ShotSense`
        Calibrated segmented SENSE geometry.
    reference : torch.Tensor
        Fixed reference image.
    rotations : torch.Tensor, default=None
        Starting shot rotation matrices, one 3 by 3 matrix per shot.
    shifts : torch.Tensor, default=None
        Starting shot translations in physical units.
    options : dict
        Fit steps, convergence tolerance and regularization options.

    Returns
    -------
    ShotPoseFit
        Estimated poses and fit residuals.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> image = tools.phantom(8).expand(4, 8, 8).contiguous()
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, ::2], masks[1, :, 1::2] = True, True
    >>> model = linop.ShotSense(maps, masks, (0.002,) * 3, coil_frame="object")
    >>> kspace = model.posed()(image)
    >>> fit = tools.estimate_shot_poses(kspace, model, image, steps=1)
    >>> fit.rotations.shape
    torch.Size([2, 3, 3])
    """
    return _estimate_shot_poses(
        kspace,
        model.maps,
        model.masks,
        reference,
        model.voxel_size,
        rotations,
        shifts,
        fixed_coils=model.coil_frame == "scanner",
        moving_phase=model.moving_phase,
        device=model.device,
        **options,
    )
