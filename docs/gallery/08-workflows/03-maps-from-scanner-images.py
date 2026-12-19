r"""
==================================
Parameter maps from scanner images
==================================

Fit voxel-wise T2 from a simulated multi-echo DICOM export, then save
the map as a derived DICOM series and a NIfTI volume. This illustrates
the workflow for images exported by a scanner when raw k-space is
unavailable.

:func:`bartorch.io.read_dicom` combines series with common spatial
geometry and returns their contrast timings.
:func:`bartorch.apps.mobafit` then fits the signal model without a
Fourier encoding. Magnitude fitting is not itself a correction for
the positive magnitude-noise floor: data formed from complex Gaussian
noise can have biased magnitude at low SNR. The simulated echoes
here have relatively high SNR.

**Learning objectives**

- Read multi-echo DICOM images and fit voxel-wise T2.
- Export parameter maps as derived DICOM and NIfTI images.

**Prerequisites:** lesson 9, :doc:`../05-model-based/01-quantitative-models`.
"""

# %%

# sphinx_gallery_start_ignore
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from cmap import Colormap
from pydicom.uid import generate_uid

from bartorch import io

WIDTH = 7.8  # inches, the width of the documentation column
# One perceptually uniform colormap per relaxation parameter (Fuderer et al.,
# Magn Reson Med 2025), the one the quantitative-models lesson reads T2 in.
NAVIA = Colormap("crameri:navia").to_matplotlib()

# A transverse slice of concentric tissue compartments -- scalp fat, grey and
# white matter, and ventricles of cerebrospinal fluid -- with the T2 and the
# proton density of each at 3 T, imaged by a CPMG train of eight echoes 10 ms
# apart.  The slice is tilted by 12 degrees about the left-right axis, as a
# transverse slice aligned to the AC-PC line is.
SIZE, ECHO_TIMES = 128, 10.0 * np.arange(1, 9)
y, x = np.mgrid[-1 : 1 : SIZE * 1j, -1 : 1 : SIZE * 1j]
radius = np.hypot(x / 0.78, y / 0.92)
ventricle = np.hypot((np.abs(x) - 0.12) / 0.08, (y + 0.05) / 0.25) < 1
compartments = {  # name: (region, T2 [ms], proton density)
    "fat": ((radius > 0.9) & (radius < 1.0), 45.0, 0.9),
    "grey matter": ((radius > 0.62) & (radius <= 0.9), 85.0, 0.8),
    "white matter": ((radius <= 0.62) & ~ventricle, 70.0, 0.7),
    "CSF": (ventricle & (radius <= 0.62), 250.0, 1.0),
}
T2 = np.zeros((SIZE, SIZE))
M0 = np.zeros((SIZE, SIZE))
for region, t2, density in compartments.values():
    T2[region], M0[region] = t2, density
support = M0 > 0

rng = np.random.default_rng(3)
sigma = 0.01
decay = M0 * np.exp(-ECHO_TIMES[:, None, None] / np.where(support, T2, 1.0))
noisy = decay + sigma * (rng.standard_normal(decay.shape) + 1j * rng.standard_normal(decay.shape))
magnitude = np.abs(noisy) * 1000.0

tilt = np.deg2rad(12.0)
affine = torch.eye(4, dtype=torch.float64)
affine[:3, :3] = torch.tensor(
    [[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]]
) @ torch.diag(torch.tensor([1.7, 1.7, 4.0], dtype=torch.float64))
affine[:3, 3] = affine[:3, :3] @ torch.tensor(
    [-(SIZE - 1) / 2, -(SIZE - 1) / 2, 0.0], dtype=torch.float64
)

scanner = Path(tempfile.mkdtemp()) / "export"
study_uid, frame_uid = generate_uid(), generate_uid()
for number, (te, image) in enumerate(zip(ECHO_TIMES, magnitude), start=101):
    io.write_dicom(
        scanner,
        torch.from_numpy(image.astype(np.float32)),
        affine,
        SeriesNumber=number,
        SeriesDescription=f"cpmg_te{te:.0f}",
        EchoTime=float(te),
        RepetitionTime=3000.0,
        PatientName="Phantom^Brain",
        PatientID="P0001",
        StudyInstanceUID=study_uid,
        FrameOfReferenceUID=frame_uid,
    )
# sphinx_gallery_end_ignore

# %%
# Synthetic DICOM export
# ----------------------
#
# Simulate eight echoes of a monoexponential spin-echo decay, spaced
# 10 ms apart, in a head phantom. Add complex Gaussian noise before
# taking the magnitude. Save the images as DICOM series 101–108
# with a shared study and frame of reference, distinct echo times
# and the same geometry (a single slice rotated 12° about the
# left-right axis). The data are synthetic rather than a patient
# acquisition.
#
# Series import
# -------------
#
# :func:`~bartorch.io.read_dicom` returns the images grouped by contrast,
# as ``(contrasts, slices, rows, columns)``. Echo times are in ms;
# the affine maps voxel indices to RAS millimetres. All series
# must cover consistent slice locations and geometry.
import torch
from blochsim.simulators import MultiEchoSimulator

from bartorch import apps, io, nlop

echoes = io.read_dicom(scanner, series=range(101, 109))
te = echoes.timings["echo_time"]

print(f"images {tuple(echoes.image.shape)}, TE {te.tolist()} ms")
voxel = echoes.affine[:3, :3].norm(dim=0)
print("voxel size", " x ".join(f"{v:.1f}" for v in voxel), "mm")

# sphinx_gallery_start_ignore
shown = (0, 3, 7)
figure, axes = plt.subplots(1, len(shown), figsize=(WIDTH, WIDTH / len(shown) + 0.4))
top = float(echoes.image.max())
for axis, echo in zip(axes, shown):
    axis.imshow(echoes.image[echo, 0], cmap="gray", vmin=0.0, vmax=top)
    axis.set_title(f"TE {te[echo]:.0f} ms")
    axis.set_axis_off()
plt.show()
# sphinx_gallery_end_ignore

# %%
# Decay fitting
# -------------
#
# Build a BlochSim multi-echo decay model on the echo times supplied
# by the DICOM metadata, wrapped with
# :func:`bartorch.nlop.BlochSignalModel`. The fitted T2 is constrained
# to 1–1000 ms, initialized at 80 ms. In magnitude mode the fit
# compares the signal model magnitude to observed magnitudes without
# explicitly modelling their noise distribution.
#
# Exclude the slice axis from the single-slice model. For volumetric
# data it would be included in the spatial shape. Set the fitted T2
# to zero where the first-echo signal is below 5 % of the peak.
images = echoes.image[:, 0].to(torch.complex64)
M = nlop.BlochSignalModel(
    MultiEchoSimulator(TE=te.tolist()),
    "T2",
    shape=tuple(images.shape[1:]),
    bounds={"T2": (1.0, 1000.0)},
)
maps = apps.mobafit(images, M, magnitude=True, T2=80.0)

head = images[0].abs() > 0.05 * images.abs().max()
t2 = torch.where(head, maps["T2"], torch.zeros(()))

for name, (region, truth, _) in compartments.items():
    median = float(t2[torch.from_numpy(region)].median())
    print(f"{name:>13}: T2 {median:6.1f} ms, simulated {truth:5.1f} ms")

# %%
# DICOM and NIfTI export
# ----------------------
#
# Save a new derived DICOM series in the input study and frame of
# reference by passing the first echo's header; the new series has
# its own series number and description. Save a NIfTI volume using
# the same affine. These are illustrative exports; for clinical
# interoperability, verify quantitative-map metadata and physical-value
# units required by the intended consuming system.
import tempfile

from pathlib import Path

output = Path(tempfile.mkdtemp())
io.write_dicom(
    output / "t2-map",
    t2,
    echoes.affine,
    header=echoes.header,
    SeriesNumber=201,
    SeriesDescription="T2 map",
    ImageType=["DERIVED", "PRIMARY", "T2 MAP"],
)
io.write_nifti(output / "t2-map.nii.gz", t2, echoes.affine)

# %%
# Verify that the exported DICOM can be read and that patient, study,
# frame of reference and geometry are preserved. Report equality without
# printing identifiers.
written = io.read_dicom(output / "t2-map")
patient = written.header.PatientID == echoes.header.PatientID
study = written.header.StudyInstanceUID == echoes.header.StudyInstanceUID
frame = written.header.FrameOfReferenceUID == echoes.header.FrameOfReferenceUID
shift = float((written.affine - echoes.affine).abs().max())
assert patient and study and frame and shift < 1e-4
print(f"same patient {patient}, same study {study}, same frame of reference {frame}")
print(f"largest affine difference {shift:.1e} mm")

# sphinx_gallery_start_ignore
figure, axes = plt.subplots(1, 2, figsize=(0.85 * WIDTH, 0.85 * WIDTH / 2 + 0.4))
truth = np.where(support, T2, 0.0)
for axis, values, title in zip(axes, (truth, written.image[0, 0].numpy()), ("simulated", "fitted")):
    handle = axis.imshow(values, cmap=NAVIA, vmin=0.0, vmax=150.0)
    axis.set_title(title)
    axis.set_axis_off()
figure.colorbar(handle, ax=axes, fraction=0.046, label="$T_2$ [ms]")
plt.show()

figure, axis = plt.subplots(figsize=(0.55 * WIDTH, 0.5 * WIDTH))
error = axis.imshow(np.abs(written.image[0, 0].numpy() - truth), cmap="magma", vmin=0.0, vmax=20.0)
axis.set_title("|fitted - simulated|")
axis.set_axis_off()
figure.colorbar(error, ax=axis, fraction=0.046, label="$|\\Delta T_2|$ [ms]")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the fitted T2 map in ms with the simulated values. Long
# T2 estimates are more sensitive to noise here because the last
# echo at 80 ms is still early in their decay.
