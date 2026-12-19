r"""
===============================
Subspace-constrained T1 mapping
===============================

Estimate T1 from a simulated rapid inversion-recovery experiment
with one radial spoke per gradient echo. The spoiled gradient-echo
train produces a family of recovery curves that can be approximated
by a low-rank temporal basis [#tamir]_. Reconstruct the coefficient
maps rather than four hundred separate frames:

.. math::

   x_t(r) \approx \sum_a \Phi_{at}\,\alpha_a(r),\qquad
   y_{c,t}=\sum_a\Phi_{at}\mathrm{NUFFT}_t(S_c\alpha_a),

where :math:`\Phi` is the temporal basis, :math:`\alpha_a` its
coefficient maps, :math:`S_c` the sensitivity of coil :math:`c`,
and :math:`\mathrm{NUFFT}_t` the Fourier encoding along the
spoke acquired at time index :math:`t`.

Estimate voxel-wise T1 by dictionary matching in the
reconstructed subspace and compare with frame-by-frame matching.

**Learning objectives**

- Construct a low-rank basis for inversion-recovery signal evolution.
- Reconstruct coefficient images and estimate T1 from the recovered signal
  model.

**Prerequisites:** lessons 8 and 9, :doc:`../04-non-cartesian/02-radial-sense`
and :doc:`../05-model-based/01-quantitative-models`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
from cmap import Colormap

WIDTH = 7.8  # inches, the width of the documentation column

# Fuderer et al. (Magn Reson Med 2025) recommend one perceptually uniform
# colormap per relaxation parameter, so that a T1 map is never read as a T2 map.
LIPARI = Colormap("crameri:lipari").to_matplotlib()
NAVIA = Colormap("crameri:navia").to_matplotlib()

# Colormap, window and unit per parameter.  Both relaxation windows stop short
# of cerebrospinal fluid, so that white and grey matter -- 500 against 833 ms
# in T1, 70 against 83 ms in T2 -- take up most of the scale and CSF saturates.
STYLE = {
    "T1": (LIPARI, (0.0, 1200.0), "$T_1$ [ms]"),
    "T2": (NAVIA, (0.0, 120.0), "$T_2$ [ms]"),
}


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


def parameter(axis, values, name, title=None):
    """One relaxation map in the colormap and window its parameter is read in."""
    cmap, limits, _ = STYLE[name]
    return show(axis, values, title, vmax=limits[1], cmap=cmap, vmin=limits[0])


def scalebar(figure, axes, handle=None, label=None, name=None):
    """One colorbar for a group of panels, so none gives up width to its own."""
    if name is not None:
        cmap, limits, label = STYLE[name]
        handle = plt.cm.ScalarMappable(plt.Normalize(*limits), cmap)
    return figure.colorbar(handle, ax=axes, fraction=0.046, label=label)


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


import csv
from pathlib import Path

import brainweb_dl
import numpy as np
from brainweb_dl import get_mri

SIZE = 128
# sphinx_gallery_end_ignore

# %%
# Dictionary and temporal basis
# -----------------------------
#
# :class:`~blochsim.simulators.MPRAGESimulator` simulates inversion
# recovery under a train of spoiled gradient echoes. Here ``sampled="all"``
# samples every shot, with ``TI=0`` to the first shot. Generate a dictionary
# with 200 candidate T1 values in ms. The dictionary is initially
# ``(entries, frames)``. Transpose it to ``(frames, entries)``
# and compute its singular value decomposition. Store the leading four
# left singular vectors, transposed into the convention
# ``(coefficients, frames)`` required by the encoding.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import linop, optim, priors
from blochsim.simulators import MPRAGESimulator

COILS = 8
FRAMES = 400
RANK = 4

TR = 4.1  # ms
FLIP = 6.0  # degrees

t1_values = torch.linspace(100.0, 4500.0, 200)  # ms

sequence = MPRAGESimulator(TI=0.0, flip=FLIP, TR=TR, nshots=FRAMES, reference=0, sampled="all")
dictionary = torch.as_tensor(sequence.simulate(T1=t1_values))

atoms = dictionary.T.to(torch.complex64)  # (frames, entries)
left = torch.linalg.svd(atoms, full_matrices=False)[0]
basis = left[:, :RANK].T.contiguous()  # (RANK, frames)

print(f"dictionary {tuple(dictionary.shape)}, basis {tuple(basis.shape)}")

# sphinx_gallery_start_ignore
spectrum = torch.linalg.svdvals(dictionary.T.to(torch.complex64))
figure, (left_axis, right_axis) = plt.subplots(
    1, 2, figsize=(WIDTH, 3.6), gridspec_kw={"width_ratios": (1.5, 1.0)}, layout="constrained"
)
time_ms = np.arange(FRAMES) * TR
steady = dictionary[:, -1:].conj() / dictionary[:, -1:].abs()
for value in (300.0, 800.0, 1400.0, 4000.0):
    entry = int((t1_values - value).abs().argmin())
    curve = (torch.as_tensor(dictionary[entry]) * steady[entry]).real
    left_axis.plot(time_ms, curve.numpy(), label=f"{t1_values[entry]:.0f} ms")
left_axis.axhline(0.0, color="#8a8a8a", lw=0.6)
left_axis.set_xlabel("time after the inversion [ms]")
left_axis.set_ylabel("signal [a.u.]")
left_axis.legend(
    title="$T_1$", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False
)
left_axis.set_title("dictionary entries")
right_axis.semilogy(range(1, 13), (spectrum[:12] / spectrum[0]).cpu().numpy(), marker="o", ms=4)
right_axis.axvline(RANK + 0.5, color="#8a8a8a", ls="--")
right_axis.set_xticks(range(2, 13, 2))
right_axis.set_xlabel("index")
right_axis.set_ylabel("relative singular value")
right_axis.set_title("singular values")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The recovery curves differ primarily in null time, recovery rate and
# steady-state amplitude. The singular spectrum quantifies how much of
# the dictionary is represented by the leading singular vectors; increasing
# the rank reduces approximation error but introduces additional unknowns
# into the reconstruction.
#
# Multi-tissue phantom
# --------------------
#
# Construct the BrainWeb slice [#brainweb]_ from tissue-specific
# signals weighted by tissue fractions and proton density. A mixed voxel
# has a sum of recovery curves, which is not generally represented by one
# dictionary entry. This produces model mismatch even for a perfect
# reconstructed time series.

# sphinx_gallery_start_ignore
# The phantom, the relaxation maps behind it and the coil sensitivities, built
# as :doc:`/auto_examples/01-basics/02-from-kspace-to-image` builds them.
SLICE = 90  # axial, through the lateral ventricles
TISSUES = (1, 2, 3, 4, 5, 6, 8)  # everything the table gives relaxation times
MARGIN = 0.25  # what the field of view leaves around the head

table = Path(brainweb_dl.__file__).parent / "data" / "brainweb1_tissues.csv"
entries = list(csv.DictReader(table.open()))
tissue_t1 = np.array([float(row["T1 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_t2 = np.array([float(row["T2 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_pd = np.array([float(row["PD (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]

# BrainWeb's volume is indexed (inferior-superior, posterior-anterior,
# left-right), so its first axis selects an axial slice; an image is drawn from
# its first row down, so flipping puts anterior at the top.
fractions = np.flipud(get_mri(sub_id=0, contrast="fuzzy")[SLICE])[..., list(TISSUES)].copy()

# A square field of view around the head, with a margin for the aliasing of an
# undersampled acquisition to fold into.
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

# Where each class sits in ``memberships``, by the name the table gives it.
CLASS = {entries[label]["Tissue"]: index for index, label in enumerate(TISSUES)}

weights = memberships * torch.as_tensor(tissue_pd)[:, None, None]
share = weights.sum(0).clamp(min=1e-6)
T1 = (weights * torch.as_tensor(tissue_t1)[:, None, None]).sum(0) / share
T2 = (weights * torch.as_tensor(tissue_t2)[:, None, None]).sum(0) / share
proton_density = weights.sum(0) / weights.sum(0).max()

# A T1-weighted spin echo, at a repetition time of 600 ms and an echo time of
# 12 ms.
signal = (
    proton_density
    * (1 - torch.exp(-600.0 / T1.clamp(min=1e-3)))
    * torch.exp(-12.0 / T2.clamp(min=1e-3))
)
signal = torch.where(T1 > 0, signal, torch.zeros(()))
signal = signal / signal.max()

# A smooth quadratic phase, so that nothing depends on the image being real.
grid_y, grid_x = torch.meshgrid(
    torch.linspace(-1.0, 1.0, SIZE), torch.linspace(-1.0, 1.0, SIZE), indexing="ij"
)
image = (signal * torch.exp(0.8j * (grid_x**2 - 0.5 * grid_y**2))).to(torch.complex64)

# One inversion-recovery curve per tissue class, from the same signal model the
# dictionary came from, combined by membership and proton density.
curves = torch.as_tensor(sequence.simulate(T1=torch.as_tensor(tissue_t1)))
series = torch.zeros(FRAMES, SIZE, SIZE, dtype=torch.complex64)
occupancy = torch.zeros(SIZE, SIZE)
for index in range(len(TISSUES)):
    weighted = memberships[index] * float(tissue_pd[index])
    series += weighted[None].to(torch.complex64) * curves[index][:, None, None]
    occupancy += weighted
# sphinx_gallery_end_ignore

# %%
# Acquisition
# -----------
#
# One golden-angle spoke is sampled per TR (4.1 ms) for 400 repetitions,
# or 1.64 s of the gradient-echo train. Individual frames have only one
# of approximately 201 spokes required by a conventional radial Nyquist
# criterion. Reshape the trajectory to
# ``(frames, 1, readout, 3)`` in grid units. The eight coil sensitivity
# maps are RSS-normalized and the complex sample variance is :math:`10^{-5}`.
# The fully sampled steady-state SNR printed below is an illustrative
# reference for this noise scale, not a measured SNR of the accelerated
# frames.
trajectory = bt.traj(
    readout=SIZE,
    spokes=FRAMES,
    radial=True,
    golden=True,
)
trajectory = trajectory.reshape(FRAMES, 1, SIZE, 3)

sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

frames = linop.NoncartesianSense(
    sensitivities,
    (FRAMES, SIZE, SIZE),
    traj=trajectory,
)
measured = bt.noise(frames(series), variance=1e-5, seed=5)

# sphinx_gallery_start_ignore
# The NUFFT is scaled so that a unitary transform leaves the noise standard
# deviation per voxel equal to that per sample.
white_matter = memberships[CLASS["WM"]] > 0.9
steady = float(series[-1].abs()[white_matter].mean())
print(f"white-matter SNR of a fully sampled steady-state image: {steady / 1e-5**0.5:.0f}")
# sphinx_gallery_end_ignore

# %%
# For data simulation, ``frames`` encodes the complete signal series.
# For reconstruction, ``basis`` reduces the image shape to the four
# coefficient maps; the basis combines their encoded contributions for
# each acquired spoke.
A = linop.NoncartesianSense(
    sensitivities,
    (RANK, SIZE, SIZE),
    traj=trajectory,
    basis=basis,
)
print(f"{A.ishape} -> {A.oshape}")
print(A.plan)

# %%
# Spatial regularization
# ----------------------
#
# Inspect the encoding plan, including the subspace rank. The normal
# operator may use the subspace-contracted PSF rather than explicitly
# synthesizing every frame on each iteration.
#
# Apply spatial total variation [#rof]_ to the coefficient maps,
# which are approximately piecewise constant within uniform tissues.
# Locally low-rank regularization is another option [#llr]_;
# its low-rank constraint and shrinkage strength can bias curves within
# blocks containing multiple tissue types.
#
# Use 40 ADMM iterations with ``rho=0.05``. The ADMM penalty
# affects convergence speed; it is not the regularization functional's
# weight. The lower penalty in this experiment improves convergence
# of the weaker subspace components within the chosen iteration budget.
data = measured / optim.data_scaling(measured[..., None], A=A)
term = priors.TotalVariation(axes=(-1, -2), weight=0.001)
coefficients = optim.admm(data, A, term, maxiter=40, rho=0.05)

# The series at every time point, from its coefficients.
recovered = torch.einsum("af,ayx->fyx", basis, coefficients)

# %%
# For comparison, reconstruct each frame independently by a radial
# density-compensated adjoint NUFFT, with just one spoke per frame.
density = torch.linalg.norm(trajectory.real[..., :2], dim=-1).clamp(min=0.25)
gridded = frames.H(measured * density.to(torch.complex64))

for name, estimate in (("frame by frame", gridded), ("subspace", recovered)):
    nrmse = bt.nrmse(series.abs(), estimate.abs(), scaled=True)
    print(f"{name:>14}: NRMSE of the series {nrmse:.3f}")

# %%
# Dictionary matching
# -------------------
#
# Project the dictionary onto the same orthonormal basis and compare
# the recovered coefficient vector in each voxel with the normalized
# dictionary vectors. The largest magnitude inner product determines
# the estimated T1, independent of global complex amplitude. Match the
# frame-by-frame series in the original dictionary dimension.


def match(voxels, atoms):
    """The T1 of the atom with the largest normalized inner product."""
    voxels = voxels.reshape(len(atoms), -1)
    voxels = voxels / voxels.norm(dim=0, keepdim=True).clamp(min=1e-12)
    atoms = atoms / atoms.norm(dim=0, keepdim=True)
    best = (atoms.conj().T @ voxels).abs().argmax(0)
    return t1_values[best].reshape(SIZE, SIZE)


t1_map = match(coefficients, basis.conj() @ atoms)
t1_gridded = match(gridded, atoms)

# sphinx_gallery_start_ignore
# Where the proton density defines a curve, and the interior of each tissue
# class: the voxels one class dominates, less a one-voxel rim.
support = occupancy > 0.2 * float(occupancy.max())
dominant = memberships.argmax(0)
pure = support & (memberships.max(0).values > 0.7)


def erode(mask):
    """The mask less a one-voxel rim."""
    return -torch.nn.functional.max_pool2d(-mask.float()[None], 3, 1, 1)[0] > 0


core = {index: erode(pure & (dominant == index)) for index in CLASS.values()}
interior = torch.stack(list(core.values())).any(0)

print(f"{'':>13}  {'table':>7}  {'frame by frame':>14}  {'subspace':>8}   [ms]")
for name, index in CLASS.items():
    selected = core[index]
    if int(selected.sum()) < 20:
        continue
    print(
        f"{name:>13}  {tissue_t1[index]:7.0f}  {float(t1_gridded[selected].median()):14.0f}"
        f"  {float(t1_map[selected].median()):8.0f}   ({int(selected.sum())} voxels)"
    )
white = core[CLASS["WM"]]
for name, estimate in (("frame by frame", t1_gridded), ("subspace", t1_map)):
    relative = (estimate - T1).abs() / T1.clamp(min=1.0)
    print(
        f"{name:>14}  mean relative T1 error: interior {float(relative[interior].mean()):.3f},"
        f" whole head {float(relative[support].mean()):.3f};"
        f"  white-matter standard deviation {float(estimate[white].std()):.0f} ms"
    )
# sphinx_gallery_end_ignore

# %%
# Report median T1 within eroded masks of the dominant tissue
# classes, and relative error in the class interiors and the whole
# head. This separates predominant-tissue estimates from a region
# containing more partial-volume voxels, though it does not eliminate
# all partial-volume mixing.

# sphinx_gallery_start_ignore
figure, axes = panels(2, 2, width=0.75 * WIDTH)
for column, axis in enumerate(axes.flat):
    magnitude = coefficients[column].abs()
    show(axis, magnitude, f"$\\alpha_{column + 1}$", vmax=float(magnitude.max()))
figure.suptitle("coefficient maps, each on its own scale")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The coefficient maps represent the contributions of successive
# singular vectors. The leading mode contains most signal energy;
# the weaker modes encode differences across recovery curves. An
# orthonormal basis preserves the noise variance of independent
# white temporal data under projection, but the accelerated
# reconstruction has a different noise covariance set by the
# encoding and regularization.
#
# Synthetic inversion-recovery images
# -----------------------------------
#
# The coefficient maps and temporal basis synthesize the signal at
# all 400 modeled time points. Tissues null at different inversion
# times and approach their respective spoiled gradient-echo steady
# states.


# sphinx_gallery_start_ignore
def null_frame(label):
    curve = curves[CLASS[label]]
    oriented = (curve * curve[-1].conj()).real
    return int(torch.nonzero(oriented > 0)[0])


shown = (8, null_frame("WM"), FRAMES - 1)
top = float(series.abs().max())
reference_frames = series.abs()
recovered_frames = scaled(recovered, series)
figure, axes = panels(len(shown), 2)
for column, frame in enumerate(shown):
    show(axes[0, column], reference_frames[frame], f"t = {frame * TR:.0f} ms", vmax=top)
    show(axes[1, column], recovered_frames[frame], vmax=top)
for axis, label in zip(axes[:, 0], ("reference", "subspace")):
    axis.text(-0.04, 0.5, label, rotation=90, va="center", ha="right", transform=axis.transAxes)
plt.show()

frame = null_frame("WM")
figure, axes = panels(3)
show(axes[0, 0], reference_frames[frame], "reference", vmax=top)
show(axes[0, 1], scaled(gridded[frame], series[frame]), "frame by frame", vmax=top)
show(axes[0, 2], recovered_frames[frame], "subspace", vmax=top)
figure.suptitle(f"t = {frame * TR:.0f} ms")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare magnitude images at selected inversion times, including
# the white-matter null. The sign of the voxel signal is shown in
# the curves after rotating its late-train signal to a positive real
# value. Since the reconstruction uses normalized data, scale the
# results to the reference for comparison.

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(0.8 * WIDTH, 3.8))
time_ms = np.arange(FRAMES) * TR
for (name, label), colour in zip(
    (("white matter", "WM"), ("grey matter", "GM"), ("CSF", "CSF")), ("C0", "C1", "C2")
):
    voxel = torch.nonzero(core[CLASS[label]])
    voxel = voxel[len(voxel) // 2]
    truth = series[:, voxel[0], voxel[1]]
    estimate = recovered[:, voxel[0], voxel[1]]
    estimate = estimate * (estimate.conj() @ truth) / (estimate.conj() @ estimate)
    rotation = truth[-1].conj() / truth[-1].abs()
    axis.plot(time_ms, (truth * rotation).real.numpy(), lw=2.6, color=colour, alpha=0.45)
    axis.plot(
        time_ms, (estimate * rotation).real.numpy(), lw=1.2, ls="--", color=colour, label=name
    )
axis.axhline(0.0, color="#8a8a8a", lw=0.6)
axis.set_xlabel("time after the inversion [ms]")
axis.set_ylabel("signal [a.u.]")
axis.set_title("reference (thick) and subspace (dashed)")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# T1 map
# ------
#
# Display the fitted maps using a T1-specific colormap [#fuderer]_.
# The display range emphasizes grey and white matter; values above it,
# such as cerebrospinal fluid, saturate.

# sphinx_gallery_start_ignore
figure, axes = panels(3)
parameter(axes[0, 0], torch.where(support, T1, torch.zeros(())), "T1", "reference")
parameter(axes[0, 1], torch.where(support, t1_gridded, torch.zeros(())), "T1", "frame by frame")
parameter(axes[0, 2], torch.where(support, t1_map, torch.zeros(())), "T1", "subspace")
scalebar(figure, axes[0], name="T1")
plt.show()

figure, axes = panels(2, width=0.85 * WIDTH)
for axis, name, estimate in (
    (axes[0, 0], "frame by frame", t1_gridded),
    (axes[0, 1], "subspace", t1_map),
):
    difference = torch.where(support, 100 * (estimate - T1).abs() / T1.clamp(min=1.0), 0.0)
    handle = show(axis, difference.numpy(), name, vmax=25.0, cmap="magma")
figure.colorbar(handle, ax=axes[0], fraction=0.046, label="$|\\Delta T_1| / T_1$ [%]")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The frame-by-frame estimates still benefit from temporal
# incoherence of the radial aliasing, a property also exploited in
# MR fingerprinting [#mrf]_. The subspace-constrained reconstruction
# exploits all spokes jointly, reducing the scatter visible in
# predominant-tissue regions.
#
# For long T1, signal differences between neighboring dictionary
# entries become smaller. Under ideal spoiling the apparent relaxation
# time during the train is
#
# .. math::
#
#    T_1^* = \left(T_1^{-1}-\frac{\log\cos\alpha}{T_R}\right)^{-1},
#
# where :math:`\alpha` is flip angle and :math:`T_R` is TR
# [#deichmann]_. At 6° and 4.1 ms this rate imposes an upper limit
# of approximately 750 ms on the apparent relaxation time even for
# arbitrarily long T1. Long T1 can therefore be poorly conditioned for
# this acquisition. A lower flip angle or a longer train may improve
# sensitivity to long T1, with other trade-offs.
#
# The reference T1 is a proton-density-weighted average of tissue
# values; it is not the exact single-exponential fit to a mixed-voxel
# signal. Differences at tissue boundaries thus include model mismatch.
# Both reconstruction methods are subject to this limitation.

# %%
#
# References
# ----------
#
# .. [#tamir] Tamir JI, Uecker M, Chen W, Lai P, Alley MT, Vasanawala SS, Lustig M. T2
#    shuffling: sharp, multicontrast, volumetric fast spin-echo imaging.
#    *Magn Reson Med* 77(1):180-195 (2017). https://doi.org/10.1002/mrm.26102
#
# .. [#rof] Rudin LI, Osher S, Fatemi E. Nonlinear total variation based noise removal
#    algorithms. *Physica D* 60(1-4):259-268 (1992).
#    https://doi.org/10.1016/0167-2789(92)90242-F
#
# .. [#llr] Zhang T, Pauly JM, Levesque IR. Accelerating parameter mapping with a
#    locally low rank constraint. *Magn Reson Med* 73(2):655-661 (2015).
#    https://doi.org/10.1002/mrm.25161
#
# .. [#mrf] Ma D, Gulani V, Seiberlich N, Liu K, Sunshine JL, Duerk JL, Griswold MA.
#    Magnetic resonance fingerprinting. *Nature* 495(7440):187-192 (2013).
#    https://doi.org/10.1038/nature11971
#
# .. [#deichmann] Deichmann R, Haase A. Quantification of T1 values by SNAPSHOT-FLASH
#    NMR imaging. *J Magn Reson* 96(3):608-612 (1992).
#    https://doi.org/10.1016/0022-2364(92)90347-A
#
# .. [#fuderer] Fuderer M, Wichtmann B, Crameri F, de Souza NM, Baeßler B, Gulani V,
#    et al. Color-map recommendation for MR relaxometry maps. *Magn Reson Med*
#    93(2):490-506 (2025). https://doi.org/10.1002/mrm.30290
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
