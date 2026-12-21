r"""
=====================
Gradient nonlinearity
=====================

Correct the geometric warping and intensity modulation produced by
nonlinear gradient fields. The example uses a synthetic spherical-harmonic
description of a gradient coil [#janke]_ and a coronal grid phantom
acquired over a 450 mm FOV; no proprietary gradient coefficients are
required.

**Learning objectives**

- Construct a gradient nonlinearity correction from spherical-harmonic
  coefficients.
- Compare geometric unwarping and Jacobian intensity correction with the
  known phantom.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def displacement_at(displacement_mm, offset_mm, r):
    """Mean |displacement| at ``r`` mm from isocentre on the z and x axes."""
    along_z = np.abs(offset_mm[..., 0]) - r
    along_x = np.abs(offset_mm[..., 1]) - r
    on_z = (np.abs(along_z) < VOXEL_MM / 2) & (np.abs(offset_mm[..., 1]) < VOXEL_MM)
    on_x = (np.abs(along_x) < VOXEL_MM / 2) & (np.abs(offset_mm[..., 0]) < VOXEL_MM)
    return (
        np.abs(displacement_mm[on_z, 0]).mean(),
        np.abs(displacement_mm[on_x, 1]).mean(),
    )


# sphinx_gallery_end_ignore
import numpy as np
import torch

from bartorch import tools

# %%
# Gradient coefficients
# ---------------------
#
# :class:`~bartorch.tools.GradientCoefficients` represents each gradient
# field's deviation from linearity with cosine and sine spherical-harmonic
# coefficients :math:`\alpha_{nm}` and :math:`\beta_{nm}`, normalized over
# the reference radius :math:`R_0` in the Siemens convention. Positions
# are in scanner coordinates; an all-zero correction table corresponds
# to a linear gradient system.
#
# This simulation uses third-order terms :math:`\alpha_{31}` for x,
# :math:`\beta_{31}` for y and :math:`\alpha_{30}` for z. The z harmonic
# is proportional to :math:`z(2z^2-3x^2-3y^2)`. Their signs and amplitudes
# are chosen to illustrate spatial compression and expansion, with a
# larger correction along z.
ORDER = 3
alpha = np.zeros((3, ORDER + 1, ORDER + 1))
beta = np.zeros_like(alpha)
alpha[0, 3, 1] = -0.04  # x gradient
beta[1, 3, 1] = -0.04  # y gradient
alpha[2, 3, 0] = -0.06  # z gradient
coil = tools.GradientCoefficients(
    basis="normalized", alpha=alpha, beta=beta, reference_radius_mm=250.0
)

# %%
# Image geometry
# --------------
#
# The coronal slice passes through isocentre and contains 256 x 256 voxels
# over a 450 mm FOV (approximately 1.8 mm spacing). Rows increase along
# the negative scanner z direction and columns along positive scanner x.
# The columns of the orientation matrix give the scanner-coordinate
# directions of the array axes.
SIZE, FOV_MM = 256, 450.0
VOXEL_MM = FOV_MM / SIZE
coronal = np.array([[0.0, 1.0], [0.0, 0.0], [-1.0, 0.0]])
unwarp = tools.Gradunwarp(
    coil,
    shape=(SIZE, SIZE),
    fov_mm=(FOV_MM, FOV_MM),
    orientation=coronal,
)

# %%
# :class:`~bartorch.tools.Gradunwarp` evaluates the gradient field on
# the corrected voxel grid. Its ``source_grid`` gives the corresponding
# interpolation coordinates in the distorted acquisition. Subtract the
# regular voxel indices to obtain the displacement.
grid = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
index = np.stack(grid, axis=-1)
displacement_mm = (unwarp.source_grid - index) * VOXEL_MM
offset_mm = (index - (SIZE - 1) / 2) * VOXEL_MM

# sphinx_gallery_start_ignore
for r in (100, 150, 200):
    along_z, along_x = displacement_at(displacement_mm, offset_mm, r)
    print(
        f"{r} mm from isocentre: displacement {along_z:4.1f} mm along z, {along_x:4.1f} mm along x"
    )
# sphinx_gallery_end_ignore

# %%
# The cubic distance dependence follows from the chosen third-order
# harmonics. The table shows the corresponding displacements along the x
# and z axes.
#
# Simulated acquisition
# ---------------------
#
# The continuous grid phantom has a diameter of 420 mm, with grid lines
# 30 mm apart. Let :math:`r` denote a physical position and
# :math:`d(r)` its encoding displacement. The acquired coordinate is
# :math:`p=r+d(r)`; fixed-point iteration finds the corresponding
# physical position given :math:`p`. Intensity is divided by the
# Jacobian determinant of the mapping to account for the difference in
# physical voxel volume.

# sphinx_gallery_start_ignore


def grid_phantom(position):
    """Disc with a grid of lines, at positions in voxel units."""
    y, x = position[..., 0] - (SIZE - 1) / 2, position[..., 1] - (SIZE - 1) / 2
    spacing = 30.0 / VOXEL_MM
    lines = np.maximum(
        np.exp(-0.5 * (((y % spacing) - spacing / 2) / 0.8) ** 2),
        np.exp(-0.5 * (((x % spacing) - spacing / 2) / 0.8) ** 2),
    )
    disc = 1.0 / (1.0 + np.exp((np.hypot(x, y) - 210.0 / VOXEL_MM) / 0.8))
    return disc * (0.3 + 0.7 * lines)


def at(values, position):
    return ndimage.map_coordinates(values, np.moveaxis(position, -1, 0), order=3, mode="nearest")


shift = unwarp.source_grid - index  # voxels
encoded = index.astype(float)
for _ in range(30):
    encoded = index - np.stack([at(shift[..., c], encoded) for c in range(2)], axis=-1)

acquired = grid_phantom(encoded) / at(unwarp.jacobian_grid, encoded)
truth = grid_phantom(index.astype(float))

ZOOM = (slice(8, 88), slice(8, 88))
grid_lines = grid_phantom(index.astype(float)) > 0.65


def boxed(axis):
    axis.add_patch(
        Rectangle(
            (ZOOM[1].start, ZOOM[0].start),
            ZOOM[1].stop - ZOOM[1].start,
            ZOOM[0].stop - ZOOM[0].start,
            fill=False,
            edgecolor="C0",
            linewidth=1.2,
        )
    )


nan = np.nan
inside = truth > 0.1
figure, axes = plt.subplots(1, 3, figsize=(7.8, 2.8), width_ratios=(1.15, 1.2, 1.2))
show(axes[0], acquired, "acquired")
boxed(axes[0])
handle = show(
    axes[1],
    np.where(inside, np.linalg.norm(displacement_mm, axis=-1), nan),
    "displacement",
    0,
    10,
    "magma",
)
figure.colorbar(handle, ax=axes[1], fraction=0.046, label="mm")
handle = show(
    axes[2],
    np.where(inside, unwarp.jacobian_grid, nan),
    "Jacobian determinant",
    0.7,
    1.3,
    "RdBu_r",
)
figure.colorbar(handle, ax=axes[2], fraction=0.046)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Near isocentre the third-order displacement is small. The selected
# z-gradient term compresses regions towards isocentre along z, whereas
# the selected x-gradient term expands regions along x. The Jacobian
# determinant describes local changes in voxel volume.
#
# Geometric and intensity correction
# ----------------------------------
#
# :class:`~bartorch.tools.Gradunwarp` interpolates the distorted image
# on its source grid using cubic B-splines and applies the Jacobian
# determinant. The ``jacobian=False`` variant isolates geometric
# correction.
image = torch.as_tensor(acquired, dtype=torch.float32)
corrected = unwarp(image).numpy()

geometry = tools.Gradunwarp(
    coil,
    shape=(SIZE, SIZE),
    fov_mm=(FOV_MM, FOV_MM),
    orientation=coronal,
    jacobian=False,
)
geometry_only = geometry(image).numpy()

# sphinx_gallery_start_ignore


def nrmse(image):
    return float(np.linalg.norm(image - truth) / np.linalg.norm(truth))


print(f"acquired       NRMSE {nrmse(acquired):.3f}")
print(f"geometry only  NRMSE {nrmse(geometry_only):.3f}")
print(f"corrected      NRMSE {nrmse(corrected):.3f}")

figure, axes = plt.subplots(1, 2, figsize=(7.8, 4.1))
for axis, values, title in ((axes[0], acquired, "acquired"), (axes[1], corrected, "corrected")):
    show(axis, values, title)
    axis.contour(grid_lines, levels=[0.5], colors="C1", linewidths=0.9)
    boxed(axis)
figure.suptitle("orange: grid of the object")
plt.show()

figure, axes = plt.subplots(2, 2, figsize=(7.0, 7.4))
for axis, values, title in zip(
    axes.flat,
    (truth, acquired, geometry_only, corrected),
    ("object", "acquired", "geometry only", "corrected"),
):
    show(axis, values[ZOOM], title)
figure.suptitle("superior right corner (blue box)")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.5))
for axis, values, title in zip(axes, (geometry_only, corrected), ("geometry only", "corrected")):
    handle = show(
        axis,
        np.where(inside, values - truth, nan),
        f"{title} - object",
        -0.3,
        0.3,
        "RdBu_r",
    )
figure.colorbar(handle, ax=axes, shrink=0.9, label="difference")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.6), sharey=True)
centre = SIZE // 2
for axis, profile, position, label in (
    (axes[0], lambda v: v[:centre, centre], -offset_mm[:centre, 0, 0], "z [mm], superior"),
    (axes[1], lambda v: v[centre, centre:], offset_mm[0, centre:, 1], "x [mm]"),
):
    for values, title, style, width in (
        (truth, "object", "-", 3.0),
        (acquired, "acquired", "-", 1.2),
        (corrected, "corrected", "--", 1.2),
    ):
        axis.plot(position, profile(values), style, label=title, linewidth=width)
    axis.set_xlim(0, 225)
    axis.set_xlabel(label)
axes[0].set_ylabel("signal")
axes[0].set_title("along z")
axes[1].set_title("along x")
figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The grid lines align with the phantom after geometric correction; the
# intensity residual reflects local changes in voxel volume until the
# Jacobian correction is also applied. Remaining error includes
# interpolation and loss of spatial resolution in compressed regions.
#
# For scanner data, :meth:`~bartorch.tools.GradientCoefficients.from_file`
# reads the coefficient table, and :meth:`~bartorch.tools.Gradunwarp.from_mrd`
# or :meth:`~bartorch.tools.Gradunwarp.from_affine` obtains image geometry.
# An in-plane correction does not account for through-plane displacement;
# volume correction requires appropriate volumetric data.
#
# Coefficient dependence
# ----------------------
#
# Vary the z-gradient coefficient and evaluate displacement at a position
# 200 mm superior to isocentre.
for term in (-0.03, -0.06, -0.12):
    stronger = alpha.copy()
    stronger[2, 3, 0] = term
    trial = tools.Gradunwarp(
        tools.GradientCoefficients(
            basis="normalized",
            alpha=stronger,
            beta=beta,
            reference_radius_mm=250.0,
        ),
        shape=(SIZE, SIZE),
        fov_mm=(FOV_MM, FOV_MM),
        orientation=coronal,
    )
    moved_mm = (trial.source_grid - index) * VOXEL_MM
    along_z, _ = displacement_at(moved_mm, offset_mm, 200)
    print(f"alpha_30 = {term:+.2f}: {along_z:4.1f} mm at z = 200 mm")

# %%
# For a fixed spatial position the displacement is linear in the harmonic
# coefficient. Changing its sign reverses the corresponding displacement.

# %%
#
# References
# ----------
#
# .. [#janke] Janke A, Zhao H, Cowin GJ, Galloway GJ, Doddrell DM. Use of
#    spherical harmonic deconvolution methods to compensate for nonlinear
#    gradient effects on MRI images. *Magn Reson Med* 52(1):115-122 (2004).
#    https://doi.org/10.1002/mrm.20122
