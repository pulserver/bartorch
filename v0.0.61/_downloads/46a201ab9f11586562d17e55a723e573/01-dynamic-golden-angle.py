r"""
===============================
Dynamic golden-angle radial MRI
===============================

Reconstruct a simulated dynamic contrast-enhanced series from one
continuous golden-angle radial acquisition. Group consecutive spokes
into frames, then compare independent density-compensated adjoint
reconstructions with joint reconstruction regularized by temporal total
variation (GRASP [#feng]_).

The golden-angle increment of :math:`180^\circ/\varphi\approx111.25^\circ`,
with :math:`\varphi=(1+\sqrt{5})/2`, provides dispersed radial
sampling over contiguous groups of spokes [#winkelmann]_. The angular
coverage depends on the number of spokes, but the absence of a fixed
frame boundary allows retrospective selection of frame length.

**Learning objectives**

- Group a continuous golden-angle radial acquisition into temporal frames.
- Compare independent adjoint reconstructions with temporal-TV
  reconstruction.

**Prerequisites:** lessons 7 and 8,
:doc:`../04-non-cartesian/01-trajectories-and-transforms` and
:doc:`../04-non-cartesian/02-radial-sense`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt

WIDTH = 7.8  # inches, the width of the documentation column


def panels(columns, rows=1, width=WIDTH):
    """A row (or grid) of frameless square image panels."""
    side = width / columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(width, rows * side + 0.5))
    for axis in axes.flat:
        axis.set_axis_off()
    return figure, axes


def show(axis, values, title=None, vmax=None, cmap="gray", vmin=0.0):
    """One panel, of a magnitude by default."""
    values = values.detach().abs().cpu().numpy() if hasattr(values, "detach") else values
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    if title is not None:
        axis.set_title(title)
    return handle


def errors(figure, axes, estimates, reference, scale):
    """|estimate - reference| relative to the reference's peak, on one scale."""
    peak = float(reference.abs().max())
    for axis, estimate in zip(axes, estimates):
        difference = (scaled(estimate, reference) - reference.abs()).abs() / peak
        handle = show(axis, difference, cmap="magma", vmax=scale)
    return figure.colorbar(handle, ax=axes, fraction=0.046, label="|error| / peak")


def scaled(estimate, reference):
    """``estimate`` scaled to ``reference`` in the least-squares sense."""
    a, b = estimate.abs().double(), reference.abs().double()
    return (float((a * b).sum() / (a * a).sum()) * a).float()


# The phantom: the BrainWeb [#brainweb]_ slice of the course lessons, as a
# T1-weighted spin-echo image with a smooth phase.
import csv
from pathlib import Path

import brainweb_dl
import numpy as np
from brainweb_dl import get_mri

import torch

SIZE = 128
SLICE = 90  # axial, through the lateral ventricles
TISSUES = (1, 2, 3, 4, 5, 6, 8)
MARGIN = 0.25

table = Path(brainweb_dl.__file__).parent / "data" / "brainweb1_tissues.csv"
entries = list(csv.DictReader(table.open()))
tissue_t1 = np.array([float(row["T1 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_t2 = np.array([float(row["T2 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_pd = np.array([float(row["PD (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
fractions = np.flipud(get_mri(sub_id=0, contrast="fuzzy")[SLICE])[..., list(TISSUES)].copy()

occupied = np.nonzero(fractions.sum(-1) > 0.5)
middle = [int((axis.min() + axis.max()) / 2) for axis in occupied]
half = int(round((1 + MARGIN) * max(axis.max() - axis.min() for axis in occupied) / 2))
source = tuple(
    slice(max(0, c - half), min(n, c + half)) for c, n in zip(middle, fractions.shape[:2])
)
box = np.zeros((2 * half, 2 * half, fractions.shape[-1]), dtype=np.float32)
box[tuple(slice(s.start - (c - half), s.stop - (c - half)) for s, c in zip(source, middle))] = (
    fractions[source]
)
memberships = torch.nn.functional.interpolate(
    torch.as_tensor(box).permute(2, 0, 1)[None],
    size=(SIZE, SIZE),
    mode="bilinear",
    align_corners=False,
)[0]
CLASS = {entries[label]["Tissue"]: index for index, label in enumerate(TISSUES)}

weights = memberships * torch.as_tensor(tissue_pd)[:, None, None]
share = weights.sum(0).clamp(min=1e-6)
T1 = (weights * torch.as_tensor(tissue_t1)[:, None, None]).sum(0) / share
T2 = (weights * torch.as_tensor(tissue_t2)[:, None, None]).sum(0) / share
proton_density = weights.sum(0) / weights.sum(0).max()
signal = (
    proton_density
    * (1 - torch.exp(-600.0 / T1.clamp(min=1e-3)))
    * torch.exp(-12.0 / T2.clamp(min=1e-3))
)
signal = torch.where(T1 > 0, signal, torch.zeros(()))
signal = signal / signal.max()
grid_y, grid_x = torch.meshgrid(
    torch.linspace(-1.0, 1.0, SIZE), torch.linspace(-1.0, 1.0, SIZE), indexing="ij"
)
image = (signal * torch.exp(0.8j * (grid_x**2 - 0.5 * grid_y**2))).to(torch.complex64)
# sphinx_gallery_end_ignore

# %%
# Dynamic object
# --------------
#
# Enhance the BrainWeb slice [#brainweb]_ using a gamma-variate time
# course, with stronger enhancement in grey than white matter and
# unchanged cerebrospinal fluid. This synthetic signal model illustrates
# contrast changes rather than quantitative perfusion kinetics. The
# anatomical structures remain stationary across frames.
FRAMES = 16
SPOKES = 13  # per frame

# Relative enhancement at the peak of the bolus, per tissue class.
CLASSES = {"grey matter": ("GM", 0.8), "white matter": ("WM", 0.25)}

# sphinx_gallery_start_ignore
moment = torch.linspace(0.0, 1.0, FRAMES)
bolus = (moment / 0.25) ** 3 * torch.exp(3.0 - 3.0 * moment / 0.25)
bolus = bolus / bolus.max()

series = image[None].repeat(FRAMES, 1, 1)
for label, weight in CLASSES.values():
    enhancing = (memberships[CLASS[label]] * image).to(torch.complex64)
    series = series + weight * enhancing[None] * bolus[:, None, None]

top = float(series.abs().max())
peak_frame = int(bolus.argmax())
chosen = (0, peak_frame, FRAMES - 1)
figure, axes = panels(3)
for axis, frame in zip(axes[0], chosen):
    show(axis, series[frame], f"frame {frame}", vmax=top)
figure.suptitle("the object before, during and after the first pass")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Acquisition
# -----------
#
# Generate all 208 radial spokes with a single golden-angle ordering,
# then group them into 16 frames of 13 contiguous spokes. For a 128-point
# full-diameter 2D radial acquisition, a common Nyquist criterion gives
# about :math:`\pi N/2\approx201` spokes per frame. Thus this frame
# length is approximately fifteenfold undersampled by that criterion.
# Use eight normalized coil sensitivity maps and complex Gaussian noise
# of variance :math:`10^{-4}` per sample.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import linop, optim, priors

COILS = 8

trajectory = bt.traj(
    readout=SIZE,
    spokes=FRAMES * SPOKES,
    radial=True,
    golden=True,
)
trajectory = trajectory.reshape(FRAMES, SPOKES, SIZE, 3)

sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

A = linop.NoncartesianSense(
    sensitivities,
    (FRAMES, SIZE, SIZE),
    traj=trajectory,
)
measured = bt.noise(A(series), variance=1e-4, seed=3)

print(f"{A.ishape} -> {A.oshape}")
print(A.plan)

# %%
# Density compensation and joint reconstruction
# ---------------------------------------------
#
# The encoding's image shape is ``(frames, y, x)``, and its
# trajectory carries a frame index. For independent adjoint
# reconstruction use radial weights proportional to :math:`|k|`,
# with a lower bound of 0.25 grid units near the centre.
#
# For joint reconstruction, minimize a least-squares data term plus
# a temporal total variation penalty. Changing angular subsets from frame
# to frame makes aliasing more incoherent along time; the penalty can
# suppress that aliasing while retaining slowly changing signal.
# Normalize the data before applying the regularization weight.
density = torch.linalg.norm(trajectory.real[..., :2], dim=-1).clamp(min=0.25)
gridded = A.H(measured * density.to(torch.complex64))

data = measured / optim.data_scaling(measured[..., None], A=A)
temporal_tv = priors.TotalVariation(axes=(-3,), weight=0.02)
temporal = optim.admm(data, A, temporal_tv, maxiter=30)

for name, volume in (("gridding", gridded), ("temporal TV", temporal)):
    nrmse = bt.nrmse(series.abs(), volume.abs(), scaled=True)
    print(f"{name:>12}: NRMSE over all frames {nrmse:.3f}")

# %%
# The temporal difference axis is ``-3``, before the spatial axes
# ``(-2, -1)``. Total variation along these latter axes instead
# penalizes spatial differences.

# sphinx_gallery_start_ignore
results = {"gridding": gridded, "temporal TV": temporal}
figure, axes = panels(3)
show(axes[0, 0], series[peak_frame], "reference", vmax=top)
for axis, (name, volume) in zip(axes[0, 1:], results.items()):
    show(axis, scaled(volume, series)[peak_frame], name, vmax=top)
figure.suptitle(f"frame {peak_frame}, peak of the first pass, {SPOKES} spokes")
plt.show()

figure, axes = panels(2, width=0.85 * WIDTH)
errors(
    figure, axes[0], [volume[peak_frame] for volume in results.values()], series[peak_frame], 0.3
)
for axis, name in zip(axes[0], results):
    axis.set_title(name)
figure.suptitle(f"error magnitude, frame {peak_frame}")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the peak-enhancement frame with the reference. The x-t profile
# below follows a line through the ventricles and surrounding grey matter;
# it reveals both temporal fluctuations due to streaks and the preservation
# of contrast dynamics.

# sphinx_gallery_start_ignore
ROW = 58
figure, axes = panels(3)
for axis, (name, volume) in zip(
    axes[0],
    (("reference", series.abs()),) + tuple((n, scaled(v, series)) for n, v in results.items()),
):
    show(axis, volume[:, ROW, :], name, vmax=top)
    axis.set_aspect("auto")
axes[0, 0].set_axis_on()
axes[0, 0].set_xticks([])
axes[0, 0].set_ylabel("frame")
axes[0, 0].set_yticks(range(0, FRAMES, 5))
for spine in axes[0, 0].spines.values():
    spine.set_visible(False)
figure.suptitle(f"x-t profile, row {ROW}")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Temporal total variation reduces frame-to-frame streak fluctuations,
# including those in non-enhancing tissue.
#
# Time-intensity curves
# ---------------------
#
# Compare mean magnitude within the grey matter across time. This
# tests whether the reconstructed signal retains the synthetic contrast
# enhancement.
region = memberships[CLASS["GM"]] > 0.6

curves = {
    "reference": series.abs(),
    "gridding": scaled(gridded, series),
    "temporal TV": scaled(temporal, series),
}
truth = curves["reference"][:, region].mean(-1)
for name in ("gridding", "temporal TV"):
    enhancement = curves[name][:, region].mean(-1)
    error = float((enhancement - truth).norm() / truth.norm())
    print(f"{name:>12}: curve NRMSE {error:.3f}")

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(0.75 * WIDTH, 3.6))
for (name, volume), style in zip(curves.items(), ("-", "o-", "s-")):
    axis.plot(range(FRAMES), volume[:, region].mean(-1).cpu().numpy(), style, ms=4, label=name)
axis.set_xlabel("frame")
axis.set_ylabel("mean signal [a.u.]")
axis.set_title("grey matter")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
axis.grid(True, alpha=0.3)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the peak and late frames of the time-intensity curves. Temporal
# TV can attenuate genuine short-lived changes as well as artifacts;
# the regularization weight therefore influences the fidelity of
# quantitative temporal measurements.
#
# Retrospective frame length
# --------------------------
#
# Regroup the same acquisition into frames of 26 and 52 contiguous
# spokes. Compare the resulting adjoint images against the references
# averaged over the respective source frames.
for join in (1, 2, 4):
    frames = FRAMES // join
    traj_j = trajectory.reshape(frames, join * SPOKES, SIZE, 3)
    data_j = measured.reshape(COILS, frames, join * SPOKES, SIZE)
    A_j = linop.NoncartesianSense(
        sensitivities,
        (frames, SIZE, SIZE),
        traj=traj_j,
    )
    k = torch.linalg.norm(traj_j.real[..., :2], dim=-1).clamp(min=0.25)
    gridded_j = A_j.H(data_j * k.to(torch.complex64))
    reference_j = series.abs().reshape(frames, join, SIZE, SIZE).mean(1)
    nrmse = bt.nrmse(reference_j, gridded_j, scaled=True)
    print(f"{join * SPOKES} spokes, {frames:2d} frames: NRMSE {nrmse:.3f}")

# %%
# Longer frames improve angular coverage while averaging the signal
# over a wider temporal window. Inspect the error against temporally
# averaged references and the loss of temporal resolution together.

# %%
#
# References
# ----------
#
# .. [#winkelmann] Winkelmann S, Schaeffter T, Koehler T, Eggers H, Doessel O. An optimal
#    radial profile order based on the Golden Ratio for time-resolved MRI.
#    *IEEE Trans Med Imaging* 26(1):68-76 (2007).
#    https://doi.org/10.1109/TMI.2006.885337
#
# .. [#feng] Feng L, Grimm R, Block KT, Chandarana H, Kim S, Xu J, Axel L, Sodickson DK,
#    Otazo R. Golden-angle radial sparse parallel MRI: combination of
#    compressed sensing, parallel imaging, and golden-angle radial sampling for
#    fast and flexible dynamic volumetric MRI. *Magn Reson Med* 72(3):707-717
#    (2014). https://doi.org/10.1002/mrm.24980
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
