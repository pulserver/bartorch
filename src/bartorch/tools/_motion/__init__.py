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
    ShotSense,
    estimate_rigid_motion,
    estimate_shot_poses,
    rigid_encoding,
    shot_sense,
)

__all__ = [
    "NavigatorMotionTracker",
    "RigidMotionEKF",
    "RigidMotionEstimate",
    "RigidRegistration",
    "ShotSense",
    "estimate_rigid_motion",
    "estimate_shot_poses",
    "reconstruct_navigator",
    "rigid_encoding",
    "shot_sense",
]
