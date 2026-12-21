r"""
=================================
Rigid head motion from navigators
=================================

Estimate the rigid head pose from three low-resolution radial navigator
planes acquired orthogonally to one another. A simulated motion trajectory
provides ground truth for comparing pose estimates before and after
Kalman filtering.

This is an illustration of navigator-based pose estimation for
prospective motion correction [#ehman]_, similar in principle to
PROMO [#promo]_. It does not simulate or modify the imaging acquisition.

**Learning objectives**

- Reconstruct three orthogonal radial navigator planes.
- Estimate rigid pose from in-plane registrations and evaluate tracking
  against known motion.

**Prerequisites:** lesson 7,
:doc:`../04-non-cartesian/01-trajectories-and-transforms`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
import numpy as np
from brainweb_dl import get_mri
from scipy import ndimage


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def nrmse(estimate, target):
    return float((estimate - target).norm() / target.norm())


def as_vector(pose):
    """A pose as (rotation vector [rad], translation [mm])."""
    rotation = Rotation.from_matrix(np.asarray(pose.matrix)[:3, :3])
    return np.concatenate([rotation.as_rotvec(), np.asarray(pose.translation)])


# The head: BrainWeb's T1-weighted volume at 2 mm, padded to 112^3.
volume = ndimage.zoom(get_mri(sub_id=0, contrast="T1").astype(np.float32), 0.5, order=1)
SIZE = 112
volume = np.pad(volume, [((SIZE - n) // 2, SIZE - n - (SIZE - n) // 2) for n in volume.shape])
volume /= volume.max()
centre = (np.array(volume.shape) - 1) / 2
VOXEL_MM = 2.0


def move(rotvec, translation_mm):
    """The volume after a rigid motion about its centre."""
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    shift = np.asarray(translation_mm) / VOXEL_MM
    return ndimage.affine_transform(
        volume, rotation.T, offset=centre - rotation.T @ (centre + shift), order=1
    )


# sphinx_gallery_end_ignore

# %%
# Head volume and coordinates
# ---------------------------
#
# The BrainWeb T1-weighted head [#brainweb]_ is downsampled to 2 mm
# isotropic resolution and padded to :math:`112^3`. Pose coordinates
# follow array axes: inferior-to-superior, posterior-to-anterior and
# left-to-right. The rotation vector is expressed in radians about the
# volume centre, with translations in mm along the same axes.
#
# Navigator acquisition
# ---------------------
#
# Three orthogonal central planes (axial, coronal and sagittal) are
# sampled along 96 golden-angle radial spokes of 56 samples each. The
# trajectories are in grid units of the 56 x 56 navigator matrix; the
# resulting resolution is 4 mm over the same FOV.
# :func:`~bartorch.tools.reconstruct_navigator` computes a
# density-compensated adjoint NUFFT with Pipe-Menon weights.
import numpy as np
import torch

import bartorch
from bartorch import tools

from scipy.spatial.transform import Rotation

NAV, SPOKES = 56, 96
golden = np.pi * (3 - np.sqrt(5))
angle = np.arange(SPOKES)[:, None] * golden
radius = np.arange(NAV) - NAV / 2
spokes = np.stack([np.cos(angle) * radius, np.sin(angle) * radius], axis=-1)
trajectory = torch.tensor(spokes.reshape(-1, 2), dtype=torch.float32)
density = bartorch.estimate_density(trajectory, (NAV, NAV))

# %%
# The two direction vectors in each entry of ``AXES`` map plane
# row and column coordinates to the volume axes. They determine the
# relationship between the in-plane registrations and the 3D pose fit.
AXES = [
    ((0, 1, 0), (0, 0, 1)),  # axial: rows A/P, columns L/R
    ((1, 0, 0), (0, 0, 1)),  # coronal: rows S/I, columns L/R
    ((1, 0, 0), (0, 1, 0)),  # sagittal: rows S/I, columns A/P
]
SPACING_MM = VOXEL_MM * SIZE / NAV


def navigator(head, noise=0.0, generator=None):
    """The three navigator planes of ``head``, with k-space noise."""
    middle = SIZE // 2
    traj = torch.nn.functional.pad(trajectory, (0, 1))[None]
    planes = []
    for plane in (head[middle], head[:, middle], head[:, :, middle]):
        plane = torch.tensor(plane, dtype=torch.complex64)
        samples = bartorch.nufft(plane, traj).reshape(1, -1)
        if noise:
            samples = samples + noise * torch.randn(
                samples.shape,
                dtype=torch.complex64,
                generator=generator,
            )
        nav = tools.reconstruct_navigator(
            samples,
            trajectory[None],
            (NAV, NAV),
            density=density,
        )
        planes.append(nav[0])
    return planes


reference = navigator(volume)

# sphinx_gallery_start_ignore
figure, axes = plt.subplots(1, 3, figsize=(7.8, 2.9))
for axis, plane, title in zip(axes, reference, ("axial", "coronal", "sagittal"), strict=True):
    axis.imshow(plane, cmap="gray", origin="lower")
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])
plt.show()
# sphinx_gallery_end_ignore

# %%
# Pose estimation
# ---------------
#
# :class:`~bartorch.tools.NavigatorMotionTracker` uses the first navigator
# as reference. Each plane is registered in 2D with
# :class:`~bartorch.tools.RigidRegistration` to estimate two in-plane
# translations and rotation about its normal. A least-squares fit combines
# the estimates from all three planes into a 3D rigid pose. Motion outside
# the plane changes its anatomy as well as its apparent pose, so these
# measurements need not be exactly consistent with a 3D rigid transformation.
rotvec = np.array([0.02, -0.03, 0.05])  # rad
translation = np.array([3.0, -2.0, 4.0])  # mm

tracker = tools.NavigatorMotionTracker(measurement_noise=1e-3)
tracker.track(reference, AXES, spacing=SPACING_MM)
moved = navigator(move(rotvec, translation))
pose = tracker.track(moved, AXES, spacing=SPACING_MM)

rotation = Rotation.from_matrix(np.asarray(pose.matrix)[:3, :3])
measured_rotvec = rotation.as_rotvec()
measured_translation = np.asarray(pose.translation)

# sphinx_gallery_start_ignore
NAMES = ("S/I", "A/P", "L/R")
print(f"{'':>14} {'truth':>7} {'measured':>9}")
for axis, name in enumerate(NAMES):
    print(
        f"rotation {name:>5} {np.degrees(rotvec[axis]):6.2f}° "
        f"{np.degrees(measured_rotvec[axis]):8.2f}°"
    )
for axis, name in enumerate(NAMES):
    print(f"shift    {name:>5} {translation[axis]:5.1f} mm {measured_translation[axis]:6.2f} mm")
# sphinx_gallery_end_ignore

# %%
# For this simulation compare the navigator from the prescribed motion
# with that simulated using the estimated pose. This comparison checks
# residual registration error; measured navigator data alone cannot
# supply an independent motion ground truth.
realigned = navigator(move(measured_rotvec, measured_translation))

# sphinx_gallery_start_ignore
for plane, before, after, target in zip(
    ("axial", "coronal", "sagittal"), reference, realigned, moved, strict=True
):
    print(
        f"{plane:>8}: NRMSE against the moved navigator, "
        f"reference {nrmse(before, target):.3f}, "
        f"measured pose {nrmse(after, target):.3f}"
    )

figure, axes = plt.subplots(2, 3, figsize=(7.8, 5.0))
for column, (plane, before, after, target) in enumerate(
    zip(("axial", "coronal", "sagittal"), reference, realigned, moved, strict=True)
):
    scale = float(target.abs().max())
    show(axes[0, column], (target - before) / scale, plane, -0.5, 0.5, "RdBu_r")
    handle = show(axes[1, column], (target - after) / scale, "", -0.5, 0.5, "RdBu_r")
for row, label in enumerate(("moved - reference", "moved - measured")):
    axes[row, 0].text(
        -0.06, 0.5, label, rotation=90, ha="right", va="center", transform=axes[row, 0].transAxes
    )
figure.colorbar(handle, ax=axes, shrink=0.8, label="difference / peak")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The residual differences in the lower row reflect pose error and the
# limits of through-plane motion estimation from 2D registrations.
#
# Dynamic motion
# --------------
#
# Simulate a sinusoidal rotation about the left-right axis (amplitude
# 2.3°, period 8 s) and a 3 mm drift along the superior-inferior axis
# over 12 s. Add complex Gaussian k-space noise to the navigators sampled
# every 0.5 s.
DT, COUNT = 0.5, 24
seconds = DT * np.arange(1, COUNT + 1)
nod = 0.04 * np.sin(2 * np.pi * seconds / 8)  # rad, about L/R
drift = 3.0 * seconds / seconds[-1]  # mm, along S/I
truth = np.zeros((COUNT, 6))
truth[:, 2], truth[:, 3] = nod, drift

generator = torch.Generator().manual_seed(0)
scan = []
for a, d in zip(nod, drift):
    head = move((0.0, 0.0, a), (d, 0.0, 0.0))
    scan.append(navigator(head, noise=0.5, generator=generator))

# %%
# Filter the estimated poses with the constant-velocity extended Kalman
# filter. ``process_noise`` controls the assumed acceleration variance
# per pose coordinate (rad²/s⁴ for rotational and mm²/s⁴ for translational
# coordinates); ``measurement_noise`` is the corresponding measurement
# variance (rad² or mm²). Compare three process-noise settings.


def track(process_noise):
    tracker = tools.NavigatorMotionTracker(
        process_noise=process_noise,
        measurement_noise=1e-4,
    )
    tracker.track(reference, AXES, spacing=SPACING_MM)
    poses = []
    for planes in scan:
        poses.append(tracker.track(planes, AXES, dt=DT, spacing=SPACING_MM))
    return poses


traces = {noise: track(noise) for noise in (1e2, 1e-3, 1e-4)}

# sphinx_gallery_start_ignore
traces = {noise: np.array([as_vector(p) for p in poses]) for noise, poses in traces.items()}
rms = {noise: np.sqrt(np.mean((trace - truth) ** 2, axis=0)) for noise, trace in traces.items()}
for noise, error in rms.items():
    print(
        f"process_noise {noise:<6g} rms error: rotation "
        + ", ".join(f"{n} {np.degrees(e):.2f}°" for n, e in zip(NAMES, error[:3], strict=True))
        + "; shift "
        + ", ".join(f"{n} {e:.2f} mm" for n, e in zip(NAMES, error[3:], strict=True))
    )

LABELS = {1e2: "process_noise 1e2", 1e-3: "1e-3", 1e-4: "1e-4"}
figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.8))
for axis, index, scale, title, label in (
    (axes[0], 2, np.degrees(1.0), "nod, about L/R", "rotation [°]"),
    (axes[1], 3, 1.0, "drift, along S/I", "shift [mm]"),
):
    axis.plot(seconds, scale * truth[:, index], color="0.55", linewidth=3.0, label="head")
    for noise, style, colour in ((1e2, ".", "C0"), (1e-3, "-", "C1"), (1e-4, "-", "C2")):
        axis.plot(
            seconds, scale * traces[noise][:, index], style, color=colour, label=LABELS[noise]
        )
    axis.set_xlabel("time [s]")
    axis.set_ylabel(label)
    axis.set_title(title)
figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Smaller process noise suppresses random registration variation but
# delays the response to changes in motion velocity. Larger process noise
# gives greater weight to the measured pose. Systematic registration bias
# is not removed by changing this parameter. Use motion dynamics and
# navigator precision relevant to the intended application when choosing
# filter settings.

# %%
#
# References
# ----------
#
# .. [#ehman] Ehman RL, Felmlee JP. Adaptive technique for high-definition MR
#    imaging of moving structures. *Radiology* 173(1):255-263 (1989).
#    https://doi.org/10.1148/radiology.173.1.2781017
#
# .. [#promo] White N, Roddey C, Shankaranarayanan A, Han E, Rettmann D,
#    Santos J, Kuperman J, Dale A. PROMO: Real-time prospective motion
#    correction in MRI using image-based tracking. *Magn Reson Med*
#    63(1):91-105 (2010). https://doi.org/10.1002/mrm.22176
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ,
#    Holmes CJ, Evans AC. Design and construction of a realistic digital
#    brain phantom. *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
