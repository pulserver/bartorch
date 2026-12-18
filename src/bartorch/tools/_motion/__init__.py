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
    """Jointly fit the reference image and relative shot poses using a ShotSense model."""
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
    """Fit relative shot poses against a fixed reference using a ShotSense model."""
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
