r"""
================================
Susceptibility distortion in EPI
================================

Estimate and correct EPI distortion using a pair of gradient-echo EPI
series acquired with opposite phase-encoding polarity [#ds001600]_.
The BIDS sidecars and NIfTI geometry specify the phase-encoding axis and
bandwidth per pixel. Compare the corrected images with each other, and
the estimated displacement field with an independently acquired gradient-echo
field map.

**Learning objectives**

- Determine the phase-encoding direction and bandwidth from image metadata.
- Estimate distortion from reversed phase-encoding acquisitions and assess
  the corrected alignment.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
"""

# %%

# sphinx_gallery_start_ignore
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage

SOURCE = "https://s3.amazonaws.com/openneuro.org/ds001600/"
CACHE = Path.home() / ".cache" / "bartorch-examples" / "ds001600"
FILES = (
    "sub-1/func/sub-1_task-rest_acq-AP_bold",
    "sub-1/fmap/sub-1_dir-PA_epi",
    "sub-1/fmap/sub-1_acq-v4_phasediff",
    "sub-1/fmap/sub-1_acq-v4_magnitude1",
)
for name in FILES:
    for suffix in (".nii.gz", ".json"):
        path = CACHE / (name + suffix)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(SOURCE + name + suffix, path.with_suffix(".part"))  # nosec B310: SOURCE is a fixed https URL
            path.with_suffix(".part").rename(path)

ORBITOFRONTAL, TEMPORAL = 21, 14
ANTERIOR = (slice(4, 30), slice(12, 52))
nan = float("nan")


def view(volume, index):
    """Axial slice with anterior at the top."""
    return volume[index].flip(0)


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def pair_figure(index):
    rows, cols = ANTERIOR
    panels = ((up, "blip-up, P to A"), (down, "blip-down, A to P"), (corrected, "corrected"))
    figure, axes = plt.subplots(2, 3, figsize=(7.8, 5.2), height_ratios=(64, 26 * 64 / 40))
    crop = float(view(corrected, index)[rows, cols].quantile(0.99))
    for column, (volume, title) in enumerate(panels):
        image = view(volume, index)
        show(axes[0, column], image / peak, title)
        axes[0, column].add_patch(
            Rectangle(
                (cols.start - 0.5, rows.start - 0.5),
                cols.stop - cols.start,
                rows.stop - rows.start,
                fill=False,
                edgecolor="C1",
                linewidth=1.5,
            )
        )
        show(axes[1, column], image[rows, cols] / crop, "")
    return figure


def overlay(first, second, index):
    """Blip-up in magenta and blip-down in green: grey where they agree."""
    a = (view(first, index) / peak).clamp(0, 1)
    b = (view(second, index) / peak).clamp(0, 1)
    return torch.stack((a, b, a), -1)


def similarity(first, second, region):
    """Correlation, and RMS difference relative to the mean image."""
    x, y = first[region].double(), second[region].double()
    correlation = torch.corrcoef(torch.stack((x, y)))[0, 1].item()
    return correlation, ((x - y).norm() / (0.5 * (x + y)).norm()).item()


def correlation(first, second, region):
    pair = torch.stack((first[region], second[region])).double()
    return torch.corrcoef(pair)[0, 1].item()


# sphinx_gallery_end_ignore

# %%
# Data and geometry
# -----------------
#
# The dataset contains a reversed-phase-encoding pair at 3 T (64 x 64,
# 44 axial slices, 3.75 x 3.75 x 4 mm) and a dual-echo gradient-echo
# field map. Average the five volumes of each EPI series to reduce random
# noise. :func:`~bartorch.io.read_nifti` returns the volumes in
# ``(volumes, z, y, x)`` order and the affine mapping voxel indices
# ``(x, y, z)`` to RAS world coordinates in mm.
import json

import torch

from bartorch import tools

from bartorch.io import read_nifti
from nibabel.orientations import aff2axcodes

blip_up_file = CACHE / "sub-1/fmap/sub-1_dir-PA_epi"
blip_down_file = CACHE / "sub-1/func/sub-1_task-rest_acq-AP_bold"
blip_up = read_nifti(f"{blip_up_file}.nii.gz")
blip_down = read_nifti(f"{blip_down_file}.nii.gz")
sidecar_up = json.loads(Path(f"{blip_up_file}.json").read_text())
sidecar_down = json.loads(Path(f"{blip_down_file}.json").read_text())

affine = blip_up.affine
spacing = affine[:3, :3].norm(dim=0).flip(0)
voxel_mm = tuple(float(v) for v in spacing)  # (z, y, x)

up = blip_up.image.mean(0)
down = blip_down.image.mean(0)

# sphinx_gallery_start_ignore
print(f"{tuple(blip_up.image.shape)} volumes, voxel (z, y, x) {voxel_mm} mm")
print("voxel axes x, y, z point to", "".join(aff2axcodes(affine.numpy())))
for label, sidecar in (("blip-up", sidecar_up), ("blip-down", sidecar_down)):
    print(f"{label:9s} {sidecar['SeriesDescription']}: {sidecar['PhaseEncodingDirection']}")
# sphinx_gallery_end_ignore

# %%
# The NIfTI voxel axes and BIDS phase-encoding directions identify
# ``j`` with the posterior-to-anterior direction and ``j-`` with
# anterior-to-posterior for these files. The phase-encoding direction
# corresponds to tensor axis 1; the readout is left-right.
#
# Phase-encoding displacement
# ---------------------------
#
# For a Cartesian EPI train, a constant off-resonance frequency induces
# a linear phase across the phase-encoding samples. With :math:`N` the
# reconstructed phase-encoding matrix size and :math:`\Delta t_{esp}`
# the effective echo spacing (including acceleration), the displacement
# magnitude in voxels is
#
# .. math::
#
#    d = \frac{\Delta f}{\mathrm{BW}_{PE}},\qquad
#    \mathrm{BW}_{PE} = \frac{1}{N\Delta t_{esp}},
#
# using the displacement sign convention of this dataset and correction.
# BIDS defines ``TotalReadoutTime`` as
# :math:`(N-1)\Delta t_{esp}`. Reversing the phase-encoding polarity
# reverses the displacement. Readout distortion is neglected in this example
# because its bandwidth per pixel is substantially larger. The acquisition
# and reconstructed phase-encoding matrix sizes coincide for these data.
lines = sidecar_up["AcquisitionMatrixPE"]
echo_spacing = sidecar_up["EffectiveEchoSpacing"]
bandwidth_pe = 1 / (lines * echo_spacing)

# sphinx_gallery_start_ignore
print(f"{lines} lines at an effective echo spacing of {1e3 * echo_spacing:.2f} ms")
print(
    f"bandwidth per pixel: {bandwidth_pe:.1f} Hz along phase encoding "
    f"(sidecar {sidecar_up['BandwidthPerPixelPhaseEncode']} Hz), "
    f"{sidecar_up['PixelBandwidth']} Hz along the readout"
)
print(f"total readout time {1e3 * sidecar_up['TotalReadoutTime']:.2f} ms")
print(
    f"100 Hz off resonance: {100 / bandwidth_pe:.1f} voxels = "
    f"{100 / bandwidth_pe * voxel_mm[1]:.1f} mm along phase encoding"
)
# sphinx_gallery_end_ignore

# %%
# The reference field map
# -----------------------
#
# The phase-difference image encodes :math:`[-\pi,\pi)` using integers
# from 0 to 4095. Divide the phase difference by
# :math:`2\pi\Delta\mathrm{TE}` to estimate off resonance in Hz,
# with the echo separation in seconds. Smooth the magnitude-weighted
# complex phasor over one voxel before taking its phase. The displacement
# prediction is in mm, along the positive phase-encoding voxel axis for
# the blip-up image. This conversion assumes an unwrapped phase difference
# within the field map's unambiguous frequency range.
phase_file = CACHE / "sub-1/fmap/sub-1_acq-v4_phasediff"
magnitude_file = CACHE / "sub-1/fmap/sub-1_acq-v4_magnitude1"
sidecar_phase = json.loads(Path(f"{phase_file}.json").read_text())
stored = read_nifti(f"{phase_file}.nii.gz").image[0]
phase = (stored - 2048) / 2048 * torch.pi
magnitude = read_nifti(f"{magnitude_file}.nii.gz").image[0]
delta_te = sidecar_phase["EchoTime2"] - sidecar_phase["EchoTime1"]

# sphinx_gallery_start_ignore
phasor = magnitude * torch.polar(torch.ones_like(phase), phase)
phasor = torch.complex(
    *(
        torch.as_tensor(ndimage.gaussian_filter(part.numpy(), 1.0))
        for part in (phasor.real, phasor.imag)
    )
)
phase = phasor.angle()
# sphinx_gallery_end_ignore

off_resonance = phase / (2 * torch.pi * delta_te)
predicted_mm = off_resonance / bandwidth_pe * voxel_mm[1]

# sphinx_gallery_start_ignore
print(
    f"echo times {1e3 * sidecar_phase['EchoTime1']:.2f} and "
    f"{1e3 * sidecar_phase['EchoTime2']:.2f} ms: unambiguous within "
    f"+/-{1 / (2 * delta_te):.0f} Hz"
)
# sphinx_gallery_end_ignore

# %%
# Reversed-gradient correction
# -----------------------------
#
# PyHySCO [#pyhysco]_ estimates a displacement :math:`b` such that the
# two images agree after resampling at :math:`y+b(y)` and
# :math:`y-b(y)`, and correcting intensity by the respective Jacobian
# determinants :math:`1\pm\partial b/\partial y`. A smoothness
# penalty and invertibility constraint regularize the deformation.
# The estimated displacement is defined on voxel faces along the
# phase-encoding axis in mm. Average adjacent faces to obtain a
# voxel-centred estimate for comparison with the field map.
#
# The full Jacobian intensity model is appropriate for the idealized
# spin-echo formulation [#andersson]_. In gradient-echo EPI, local shifts
# of the echo time may also affect T2* weighting. The implementation
# offers a first-order adjustment of the form
# :math:`1\pm\kappa\partial b/\partial y`, with
# :math:`\kappa=1-\mathrm{TE}/T_2^*` if both times are supplied;
# ``jacobian_weight`` can also be specified directly. Its benefit
# depends on the validity of that approximation; the correction below uses
# the default unweighted Jacobian. Applying a field to another acquisition
# requires a Jacobian model appropriate to that acquisition.
result = tools.SusceptibilityCorrection(
    up,
    down,
    voxel_size=voxel_mm,
    phase_encoding_axis=1,
)
faces = result.field_map
estimated_mm = (0.5 * (faces[:, 1:] + faces[:, :-1])).float()
corrected_up = result.blip_up.float()
corrected_down = result.blip_down.float()

# sphinx_gallery_start_ignore
corrected = 0.5 * (corrected_up + corrected_down)
signal = corrected > 0.15 * corrected.quantile(0.99)
signal = ndimage.binary_fill_holes(ndimage.binary_opening(signal.numpy(), iterations=1))
labels, count = ndimage.label(signal)
signal = labels == 1 + np.argmax(ndimage.sum(signal, labels, range(1, count + 1)))
brain = torch.as_tensor(
    ndimage.binary_erosion(signal, iterations=1) & (magnitude > 0.1 * magnitude.max()).numpy()
)
peak = float(corrected[brain].quantile(0.95))
# sphinx_gallery_end_ignore

# %%
# Corrected image comparison
# --------------------------
#
# Evaluate the agreement between the corrected images within a brain
# mask common to the EPI and field-map magnitude. The metrics are the
# correlation coefficient and the RMS difference normalized to the
# mean image. Agreement is a consistency check, not an independent
# geometric ground truth.

# sphinx_gallery_start_ignore
for label, pair in (("acquired", (up, down)), ("corrected", (corrected_up, corrected_down))):
    r, difference = similarity(*pair, brain)
    print(
        f"blip-up vs blip-down, {label:9s}: correlation {r:.3f}, "
        f"RMS difference {100 * difference:.0f} % of the mean image"
    )

pair_figure(ORBITOFRONTAL)
plt.show()
pair_figure(TEMPORAL)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The orbitofrontal and temporal slices show the opposing spatial
# distortions: regions compressed in one polarity are expanded in the
# other. The enlarged views highlight these differences and the
# geometry of the averaged corrected pair.

# sphinx_gallery_start_ignore
figure, axes = plt.subplots(2, 2, figsize=(7.2, 7.4))
for row, index in enumerate((ORBITOFRONTAL, TEMPORAL)):
    for column, (pair, title) in enumerate(
        (((up, down), "acquired"), ((corrected_up, corrected_down), "corrected"))
    ):
        axes[row, column].imshow(overlay(*pair, index))
        axes[row, column].set_title(f"{title}, slice {index}")
        axes[row, column].set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Magenta and green represent the two polarities in the overlays;
# grey indicates agreement. Signal loss in one polarity, for example
# through intravoxel dephasing at an air-tissue interface, cannot be
# restored by an image-domain coordinate transformation.
#
# Independent field-map comparison
# --------------------------------
#
# Compare the estimated displacement with the dual-echo field-map
# prediction both throughout the brain mask and in regions with predicted
# displacement exceeding one voxel. The field map's phase wrapping,
# spatial resolution, signal loss and shim differences can affect the
# comparison.
distorted = brain & (off_resonance.abs() > bandwidth_pe)

# sphinx_gallery_start_ignore
print("shim, EPI      ", sidecar_up["ShimSetting"])
print("shim, field map", sidecar_phase["ShimSetting"])
print(
    f"field over the brain: {off_resonance[brain].quantile(0.01):+.0f} to "
    f"{off_resonance[brain].quantile(0.99):+.0f} Hz (1st to 99th percentile)"
)
print(
    f"displaced by more than one voxel: {100 * distorted.sum() / brain.sum():.0f} % "
    "of the brain voxels"
)
for label, region in (("brain", brain), ("displaced voxels", distorted)):
    slope = torch.linalg.lstsq(
        torch.stack((predicted_mm[region], torch.ones(int(region.sum()))), 1),
        estimated_mm[region, None],
    ).solution[0, 0]
    print(
        f"estimate vs field map over the {label}: correlation "
        f"{correlation(estimated_mm, predicted_mm, region):.2f}, slope {slope:.2f}"
    )

LIMIT = 8.0
figure, axes = plt.subplots(2, 2, figsize=(7.0, 6.6))
for row, index in enumerate((ORBITOFRONTAL, TEMPORAL)):
    mask = view(brain, index)
    for column, (volume, title) in enumerate(
        ((estimated_mm, "PyHySCO estimate"), (predicted_mm, "GRE field map"))
    ):
        handle = show(
            axes[row, column],
            torch.where(mask, view(volume, index), nan),
            f"{title}, slice {index}",
            -LIMIT,
            LIMIT,
            "PuOr_r",
        )
        axes[row, column].contour(mask, levels=[0.5], colors="0.5", linewidths=0.8)
figure.colorbar(handle, ax=axes, fraction=0.05, label="displacement towards anterior [mm]")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.8, 4.6), sharex=True, sharey=True)
for axis, (region, title) in zip(axes, ((brain, "brain"), (distorted, "displaced > 1 voxel"))):
    *_, density = axis.hist2d(
        predicted_mm[region].numpy(),
        estimated_mm[region].numpy(),
        bins=48,
        range=((-12, 12), (-12, 12)),
        cmap="viridis",
        norm="log",
    )
    axis.plot([-12, 12], [-12, 12], color="C1", linewidth=1.0)
    axis.set_xlabel("field map [mm]")
    axis.set_aspect("equal")
    axis.set_title(title)
axes[0].set_ylabel("PyHySCO estimate [mm]")
figure.colorbar(density, ax=axes, fraction=0.04, label="voxels")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The displacement maps and joint histograms show the sign and amplitude
# of the estimated distortion relative to the field-map prediction.
# Interpret the fitted slope as agreement with an independent estimate,
# not absolute accuracy. Differences can arise from the smoothness penalty,
# shim differences and extrapolation in regions of severe signal loss.
#
# For a functional or diffusion series with matching geometry and field
# conditions, estimate the displacement from a short reversed-polarity
# pair and apply it to subsequent volumes with the appropriate polarity.
# Changes in head pose or field may invalidate a static correction.

# %%
#
# References
# ----------
#
# .. [#andersson] Andersson JLR, Skare S, Ashburner J. How to correct
#    susceptibility distortions in spin-echo echo-planar images: application
#    to diffusion tensor imaging. *NeuroImage* 20(2):870-888 (2003).
#    https://doi.org/10.1016/S1053-8119(03)00336-7
#
# .. [#pyhysco] Julian A, Ruthotto L. PyHySCO: GPU-enabled susceptibility
#    artifact distortion correction in seconds. *Front Neurosci* (2024).
#
# .. [#ds001600] Cieslak M, Elliott M, Satterthwaite T. Example Fieldmaps.
#    OpenNeuro, accession ds001600. https://openneuro.org/datasets/ds001600.
#    Licensed under CC-BY-SA.
