r"""
==================
Noise prewhitening
==================

Measure the effect of receive-channel noise prewhitening on Cartesian
SENSE reconstruction using a simulated correlated complex Gaussian
noise model. Estimate the covariance from a noise-only acquisition
and compare voxel-wise SNR through repeated noisy reconstructions
(pseudo-replicas [#robson]_).

For covariance :math:`\Psi`, multiplying the channels by :math:`W`
such that :math:`W\Psi W^H=I` gives the ordinary least-squares
data term the correct noise weighting [#roemer]_, [#pruessmann]_.
Apply that transformation to the encoding as well as the data (here by
calibrating coil sensitivities from the whitened data).

**Learning objectives**

- Estimate the receive-channel noise covariance and prewhiten the data.
- Measure spatial SNR using pseudo-replicas with and without prewhitening.

**Prerequisites:** lessons 2 and 3,
:doc:`../01-basics/02-from-kspace-to-image` and
:doc:`../02-parallel-imaging/01-coil-calibration`.
"""

# %%

# sphinx_gallery_start_ignore
import csv
from pathlib import Path

import brainweb_dl
import matplotlib.pyplot as plt
import numpy as np
from brainweb_dl import get_mri

import torch

WIDTH = 7.8  # inches, the width of the documentation column at 110 dpi
SIZE = 128


def panels(columns, rows=1, width=WIDTH, bars=0):
    """A row (or grid) of frameless square image panels, leaving room for
    ``bars`` colorbars in each row."""
    side = (width - 0.9 * bars) / columns
    figure, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(width, rows * (side + 0.35) + 0.2)
    )
    for axis in axes.flat:
        axis.set_axis_off()
    return figure, axes


def channel_covariance(samples):
    """Sample covariance of the channels, over every other axis."""
    flat = samples.reshape(COILS, -1)
    return (flat @ flat.conj().T) / flat.shape[1]


def off_diagonal(matrix):
    """Mean off-diagonal magnitude relative to the mean diagonal entry."""
    diagonal = torch.diagonal(matrix).abs()
    return float((matrix.abs().sum() - diagonal.sum()) / (COILS * (COILS - 1)) / diagonal.mean())


# The phantom, as lesson 2 builds it: a BrainWeb slice rendered as a
# T1-weighted spin echo (TR 600 ms, TE 12 ms) with a smooth phase.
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
white_matter = memberships[CLASS["WM"]] > 0.8
# sphinx_gallery_end_ignore

# %%
# Correlated channel noise
# ------------------------
#
# The BrainWeb slice is observed with an analytical eight-channel
# head coil. Simulate a channel correlation matrix with entries
# :math:`0.5^{|i-j|}`, where :math:`i,j` are channel indices, and
# noise standard deviations ranging from 0.6 to 1.6 times a common
# noise level.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import apps

COILS = 8
SIGMA = 0.01  # noise level, relative to the image's peak

sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

channels = torch.arange(COILS)
levels = torch.linspace(0.6, 1.6, COILS)
correlation = 0.5 ** (channels[:, None] - channels[None, :]).abs().float()
covariance = levels[:, None] * correlation * levels[None, :]

# sphinx_gallery_start_ignore
mixing = torch.linalg.cholesky(covariance).to(torch.complex64)
generator = torch.Generator().manual_seed(2)


def channel_noise(shape):
    """Complex Gaussian noise with the channel covariance above."""
    white = torch.randn(COILS, *shape, generator=generator)
    white = (white + 1j * torch.randn(COILS, *shape, generator=generator)) / 2**0.5
    return SIGMA * torch.einsum("ij,j...->i...", mixing, white.to(torch.complex64))


# sphinx_gallery_end_ignore

# %%
# Generate a zero-mean noise-only acquisition using the same channel
# covariance. :class:`bartorch.tools.NoiseWhitening` estimates that covariance
# from the noise data and multiplies channel vectors by the whitening
# matrix. Applying it to the noise-only acquisition itself checks
# the estimated covariance transformation.
noise_scan = channel_noise((SIZE, SIZE))[:, None]  # (coils, 1, y, x)
whitening = bt.NoiseWhitening(noise_scan)
whitened_scan = whitening(noise_scan)

# sphinx_gallery_start_ignore
measured = channel_covariance(noise_scan)
whitened = channel_covariance(whitened_scan)
print(f"off-diagonal covariance: {off_diagonal(measured):.3f} measured")
print(f"                         {off_diagonal(whitened):.3f} after whitening")

figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
for axis, values, title in (
    (axes[0], measured, "measured"),
    (axes[1], whitened, "whitened"),
):
    handle = axis.imshow(
        (values.abs() / values.abs().max()).numpy(), cmap="magma", vmin=0.0, vmax=1.0
    )
    axis.set_title(title)
    axis.set_xlabel("channel")
    axis.set_xticks(range(0, COILS, 2))
    axis.set_yticks(range(0, COILS, 2))
axes[0].set_ylabel("channel")
figure.colorbar(handle, ax=axes, fraction=0.046, label="|covariance| / max")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The diagonal entries of the original covariance reflect the differing
# channel noise levels; its off-diagonal entries encode correlations.
# The whitened covariance approaches the identity.
#
# Acquisition and calibration
# ---------------------------
#
# Acquire every second phase encode while retaining 24 central
# autocalibration (ACS) lines. Each replica uses the same sampling pattern
# and noiseless k-space with independently drawn channel noise.
# Calibrate ESPIRiT sensitivity maps once from the first replica for each
# pipeline (with and without whitening), then keep the maps fixed across
# replicas. The resulting SNR estimate excludes variation from
# recalibrating the maps.
CALIBRATION = 24
REPLICAS = 32

lines = torch.zeros(SIZE)
lines[::2] = 1.0
centre = slice(SIZE // 2 - CALIBRATION // 2, SIZE // 2 + CALIBRATION // 2)
lines[centre] = 1.0
pattern = lines.reshape(SIZE, 1).to(torch.complex64)

noiseless = bartorch.fft(sensitivities * image, axes=(-2, -1), unitary=True)


def acquire():
    """One replica: the noise-free k-space plus new noise, sampled."""
    noisy = noiseless + channel_noise((SIZE, SIZE))
    return (noisy * pattern)[:, None]


first = acquire()
maps_measured = bt.ecalib(first, maps=1, calib_size=CALIBRATION, crop=0.8)
maps_whitened = bt.ecalib(
    whitening(first),
    maps=1,
    calib_size=CALIBRATION,
    crop=0.8,
)

# %%
# Pseudo-replica reconstruction
# -----------------------------
#
# Reconstruct each replica using CG-SENSE and identical iteration counts
# and nominal Tikhonov weights. The two pipelines use their respective
# sensitivity calibration and noise weighting. Because calibration and data
# scaling may also differ, this is a comparison of the two full pipelines,
# not solely the effect of the whitened least-squares residual.
plain, prewhitened = [], []
for _ in range(REPLICAS):
    data = acquire()
    plain.append(apps.pics(data, maps_measured, l2=1e-3, maxiter=30))
    data = whitening(data)
    prewhitened.append(apps.pics(data, maps_whitened, l2=1e-3, maxiter=30))

plain, prewhitened = torch.stack(plain), torch.stack(prewhitened)

# %%
# Compute voxel-wise complex SNR as the magnitude of the mean
# reconstruction divided by its standard deviation across replicas.
# Report the distribution over white matter.


def snr_map(replicas):
    return replicas.mean(0).abs() / replicas.std(0)


gain = snr_map(prewhitened) / snr_map(plain)

# sphinx_gallery_start_ignore
for name, replicas in (("as measured", plain), ("prewhitened", prewhitened)):
    values = snr_map(replicas)[white_matter]
    mean, median = float(values.mean()), float(values.median())
    print(f"{name:>12}  white-matter SNR {mean:6.1f} (median {median:.1f})")
print(f"SNR ratio, prewhitened over as measured: {float(gain[white_matter].median()):.2f} (median)")

support = (image.abs() > 0.05 * float(image.abs().max())).numpy()
shared = float(snr_map(prewhitened)[white_matter].quantile(0.99))

figure, axes = panels(2, bars=1)
for axis, values, title in (
    (axes[0, 0], snr_map(plain), "SNR, as measured"),
    (axes[0, 1], snr_map(prewhitened), "SNR, prewhitened"),
):
    handle = axis.imshow(
        np.where(support, values.numpy(), np.nan), cmap="viridis", vmin=0.0, vmax=shared
    )
    axis.set_title(title)
figure.colorbar(handle, ax=axes[0], fraction=0.046, label="SNR")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), width_ratios=(1, 1.1), squeeze=False)
axes[0, 0].set_axis_off()
ratio = axes[0, 0].imshow(
    np.where(support, gain.numpy(), np.nan), cmap="RdBu_r", vmin=0.5, vmax=1.5
)
axes[0, 0].set_title("SNR ratio")
figure.colorbar(ratio, ax=axes[0, 0], fraction=0.046, label="prewhitened / as measured")
bins = np.linspace(0.0, shared, 40)
for replicas, label in ((plain, "as measured"), (prewhitened, "prewhitened")):
    axes[0, 1].hist(snr_map(replicas)[white_matter].numpy(), bins=bins, alpha=0.6, label=label)
axes[0, 1].set_xlabel("SNR in white matter")
axes[0, 1].set_ylabel("voxels")
axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The SNR maps and histogram compare prewhitened and unwhitened SENSE
# for the simulated channel covariance. The expected benefit depends on
# both the correlation and noise variances and their interaction with
# the spatial coil sensitivities. In an ideal ordinary least-squares
# model with equal, independent channel noise, further whitening gives
# no improvement in optimal linear encoding.

# %%
#
# References
# ----------
#
# .. [#roemer] Roemer PB, Edelstein WA, Hayes CE, Souza SP, Mueller OM. The NMR
#    phased array. *Magn Reson Med* 16(2):192-225 (1990).
#    https://doi.org/10.1002/mrm.1910160203
#
# .. [#pruessmann] Pruessmann KP, Weiger M, Börnert P, Boesiger P. Advances in
#    sensitivity encoding with arbitrary k-space trajectories. *Magn Reson Med*
#    46(4):638-651 (2001). https://doi.org/10.1002/mrm.1241
#
# .. [#robson] Robson PM, Grant AK, Madhuranthakam AJ, Lattanzi R, Sodickson DK,
#    McKenzie CA. Comprehensive quantification of signal-to-noise ratio and
#    g-factor for image-based and k-space-based parallel imaging
#    reconstructions. *Magn Reson Med* 60(4):895-907 (2008).
#    https://doi.org/10.1002/mrm.21728
