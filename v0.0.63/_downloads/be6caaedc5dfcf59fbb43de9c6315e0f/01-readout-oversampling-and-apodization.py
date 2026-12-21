r"""
====================================
Readout oversampling and apodization
====================================

Compare image-domain removal of readout oversampling with k-space
truncation, then quantify the trade-off between Gibbs ringing and spatial
resolution for Fermi and Hann apodization windows.

The Shepp-Logan phantom is evaluated analytically in k-space. This avoids
the finite pixel grid of an image-based simulation when comparing sampling
patterns.

**Learning objectives**

- Remove readout oversampling in the image domain and compare it with
  k-space truncation.
- Compare the effects of Fermi and Hann apodization on Gibbs ringing and
  resolution.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

LINE = {"no window": "C0", "Fermi": "C1", "Hann": "C2"}


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray", *, image=True):
    # Transpose BART-image panels for upright anatomical display only.
    handle = axis.imshow(
        values.T if image else values, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper"
    )
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def nrmse(estimate, target):
    return float((estimate - target).norm() / target.norm())


# sphinx_gallery_end_ignore
import math

import torch

import bartorch
import bartorch.tools as bt

# %%
# Readout oversampling
# --------------------
#
# For a Cartesian readout, twofold oversampling halves the k-space sample
# spacing, :math:`\Delta k_x`, and doubles the field of view (FOV).
# The sampled k-space extent and hence the nominal spatial resolution are
# unchanged. This larger FOV permits roll-off in the receiver's anti-aliasing
# filter beyond the prescribed image FOV.
#
# Here, 256 readout samples and 128 phase encodes are specified in grid
# units of the prescribed 128 x 128 matrix. The first trajectory component
# is :math:`k_x`, corresponding to the last image axis.
MATRIX = 128
phase_encodes = (torch.arange(MATRIX) - MATRIX // 2).float()
readout = (torch.arange(2 * MATRIX) - MATRIX).float() / 2
ky, kx = torch.meshgrid(phase_encodes, readout, indexing="ij")
trajectory = torch.stack([kx, ky, torch.zeros_like(kx)], dim=-1)

oversampled = bt.phantom(traj=trajectory).reshape(MATRIX, 2 * MATRIX)


def image_of(kspace):
    return bartorch.fft(kspace, axes=(-2, -1), inverse=True).abs()


# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(7.8, 4.1))
show(axis, image_of(oversampled), "256 readout samples", 0, 1.2)
axis.add_patch(Rectangle((-0.5, 63.5), 128, 128, fill=False, edgecolor="C0", linewidth=1.5))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Only the central half of the reconstructed readout FOV (outlined in the
# figure) is required. :func:`bartorch.remove_readout_oversampling` uses an
# inverse Fourier transform along the readout, a central image-domain crop and
# a forward transform. Keeping only the central half of the k-space samples
# would instead preserve the enlarged FOV and degrade readout resolution.
#
# The oversampling crop uses unitary readout transforms. Divide the
# oversampling-corrected data by
# :math:`\sqrt{2}` to compare amplitudes with the reference acquisition;
# the same amplitude scale is used for the truncated comparison.
cropped = bartorch.remove_readout_oversampling(oversampled, MATRIX, axis=-1)
cropped = cropped / math.sqrt(2)
truncated = bartorch.resize(oversampled, (MATRIX, MATRIX)) / math.sqrt(2)
reference = bt.phantom(MATRIX, kspace=True)

# sphinx_gallery_start_ignore
error = nrmse(image_of(cropped), image_of(reference))
print(f"crop against no oversampling: NRMSE {error:.1e}")

difference = image_of(cropped) - image_of(reference)
figure, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
show(axes[0, 0], image_of(reference), "no oversampling", 0, 1.2)
show(axes[0, 1], image_of(cropped), "image-domain crop", 0, 1.2)
handle = show(axes[1, 0], difference, "crop - no oversampling", -0.01, 0.01, "RdBu_r")
figure.colorbar(handle, ax=axes[1, 0], shrink=0.8)
show(axes[1, 1], image_of(truncated), "k-space truncation", 0, 1.2)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The NRMSE and difference image quantify the effect of image-domain
# cropping, including residual differences from ringing of the band-limited
# object outside the cropped FOV. K-space truncation instead doubles the
# nominal readout pixel size.
#
# Apodization
# -----------
#
# A rectangular k-space truncation produces a sinc point spread function
# (PSF) for continuous k-space coordinates. Its first side lobe has a
# magnitude of about 22 % of the peak, and an isolated step edge exhibits
# about 9 % Gibbs overshoot. Apodization attenuates high spatial frequencies,
# reducing the side lobes while broadening the main lobe [#bernstein]_.
#
# A 64 x 64 acquisition is zero-filled to 128 x 128 to resolve ringing
# between acquired image-grid points. Zero filling interpolates the image;
# it does not improve the spatial resolution.
GRID, ACQUIRED = 128, 64
image = bt.phantom(GRID).abs()
measured = bt.phantom(ACQUIRED, kspace=True)


def reconstruct(kspace):
    padded = bartorch.resize(kspace, (GRID, GRID))
    return bartorch.fft(padded, axes=(-2, -1), inverse=True).abs()


# %%
# The Fermi window (:func:`bartorch.fermi_window`) has independent
# parameters for its half-height radius and transition width. A Hann window
# (:func:`bartorch.hann_window`) tapers from the centre to zero at the
# Nyquist radius.
#
# Evaluate the PSF on a grid eight times finer than the acquisition grid.
# For a rectangular window the sinc zeros coincide with the original
# sampling grid, obscuring the side lobes on that grid.
fermi = bartorch.fermi_window((ACQUIRED, ACQUIRED), radius=0.8, width=0.08)
hann = bartorch.hann_window((ACQUIRED, ACQUIRED))
windows = {
    "no window": torch.ones(ACQUIRED, ACQUIRED),
    "Fermi": fermi,
    "Hann": hann,
}

UPSAMPLE = 8
FINE = UPSAMPLE * ACQUIRED
offset = (torch.arange(FINE) - FINE // 2) / UPSAMPLE  # in acquired pixels


def psf(window):
    fine = bartorch.resize(window.to(torch.complex64), (FINE, FINE))
    plane = bartorch.fft(fine, axes=(-2, -1), inverse=True).abs()
    profile = plane[FINE // 2]
    return profile / profile.max()


# %%
# Apply the corresponding k-space weights with :func:`bartorch.apodize`.
fermi_k = bartorch.apodize(measured, kind="fermi", radius=0.8, width=0.08)
hann_k = bartorch.apodize(measured, kind="hann")
reconstructions = {
    "no window": reconstruct(measured),
    "Fermi": reconstruct(fermi_k),
    "Hann": reconstruct(hann_k),
}

# %%
# Compare ringing (signal standard deviation in a uniform region adjacent to
# the skull), the PSF full width at half maximum (FWHM), and the largest
# normalized PSF magnitude beyond three acquired pixels. The FWHM is
# reported in pixels of the 64 x 64 acquisition rather than the interpolated
# image grid.

# sphinx_gallery_start_ignore
skull = (image > 0.9).float()[None, None]
near_skull = torch.nn.functional.max_pool2d(skull, 13, stride=1, padding=6)
near_skull = near_skull[0, 0] > 0
edges = (image - 0.2).abs().gt(1e-3).float()[None, None]
flat = torch.nn.functional.max_pool2d(edges, 5, stride=1, padding=2)[0, 0]
ringing_region = near_skull & flat.eq(0)


def fwhm(profile):
    above = torch.nonzero(profile > 0.5).flatten()
    return float(offset[above[-1]] - offset[above[0]])


print(f"{'window':>9}  {'ringing':>7}  {'side lobe':>9}  {'FWHM':>7}")
metrics = {}
for name, window in windows.items():
    profile = psf(window)
    ringing = float(reconstructions[name][ringing_region].std())
    lobe = float(profile[offset.abs() > 3].max())
    metrics[name] = (ringing, fwhm(profile))
    print(f"{name:>9}  {ringing:7.4f}  {lobe:9.1e}  {fwhm(profile):5.2f} px")

ZOOM = (slice(36, 92), slice(4, 60))
figure, axes = plt.subplots(2, 2, figsize=(7.0, 7.2))
show(axes[0, 0], image[ZOOM], "object", 0.0, 0.5)
for axis, (name, estimate) in zip(axes.flat[1:], reconstructions.items()):
    title = f"{name}, FWHM {metrics[name][1]:.2f} px"
    show(axis, estimate[ZOOM], title, 0.0, 0.5)
plt.show()

ROW = 64
figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
for name, window in windows.items():
    axes[0].semilogy(offset, psf(window).clamp_min(1e-4), color=LINE[name], linewidth=1.2)
axes[0].set_xlim(-8, 8)
axes[0].set_ylim(1e-4, 1.5)
axes[0].set_xlabel("offset [pixels, 64 matrix]")
axes[0].set_title("|PSF|")
axes[1].plot(image[ROW], color="C7", linewidth=3.0, label="object")
for name, estimate in reconstructions.items():
    axes[1].plot(estimate[ROW], color=LINE[name], linewidth=1.2, label=name)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
axes[1].set_xlim(0, 40)
axes[1].set_ylim(-0.05, 1.2)
axes[1].set_xlabel("pixel of the 128 grid")
axes[1].set_title(f"row {ROW}, across the skull")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The panels compare ringing adjacent to the skull at a common display
# scale. The smaller side lobes of the apodized PSFs correspond to reduced
# ringing. Compare the FWHM values and the edge profiles: the Hann window
# attenuates high spatial frequencies more strongly than the selected Fermi
# window.
#
# Radial and separable windows
# ----------------------------
#
# The radial window evaluates a scalar kernel on the Euclidean norm of
# normalized k-space coordinates; the separable window multiplies its values
# along individual axes. For a Fermi window of transition width 10/128,
# Bernstein et al. [#bernstein]_ report radial-to-separable ratios of 52.4 %
# and 50.7 % at the diagonal Nyquist radius in two and three dimensions.
# The radial value is 0.5 there; the separable value is the product of
# the one-dimensional kernel evaluated at :math:`1/\sqrt{d}` along each
# of :math:`d` axes.
TRANSITION = 10.0 / 128


def kernel(u):
    window = bartorch.fermi_window((4, 4), radius=1.0 - u, width=TRANSITION)
    return float(window[2, 2])


for dimensions in (2, 3):
    separable = kernel(1 / math.sqrt(dimensions)) ** dimensions
    ratio = 100 * 0.5 / separable
    print(f"{dimensions}D: radial / separable at the diagonal {ratio:.1f} %")

# sphinx_gallery_start_ignore
radial = bartorch.fermi_window((128, 128), width=TRANSITION, geometry="radial")
product = bartorch.fermi_window((128, 128), width=TRANSITION, geometry="separable")
figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
show(axes[0], radial, "radial", cmap="viridis", image=False)
handle = show(axes[1], product, "separable", cmap="viridis", image=False)
figure.colorbar(handle, ax=axes, shrink=0.9)
plt.show()

diagonal = torch.arange(64, 128)
radius = (diagonal - 64) / 64 * math.sqrt(2)
figure, axis = plt.subplots(figsize=(7.2, 3.2))
axis.plot(radius, radial[diagonal, diagonal], linewidth=1.4, label="radial")
axis.plot(radius, product[diagonal, diagonal], linewidth=1.4, label="separable")
axis.axvline(1.0, color="C7", linewidth=1.0, linestyle=":")
axis.set_xlabel("radius along the diagonal / Nyquist radius")
axis.set_ylabel("window")
axis.set_title("window along the diagonal")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The separable window retains more of the diagonal spatial frequencies.
# The radial window gives a more isotropic response on a square grid.
# Both windows normalize each axis to its own Nyquist limit, so their
# geometry follows the dimensions of the acquisition.
#
# Fermi transition width
# ----------------------
#
# With the half-height radius fixed at 0.8, vary the transition width to
# compare ringing and PSF FWHM.
shape = (ACQUIRED, ACQUIRED)
for width in (0.02, 0.05, 0.08, 0.15):
    apodized = bartorch.apodize(measured, kind="fermi", radius=0.8, width=width)
    window = bartorch.fermi_window(shape, radius=0.8, width=width)
    ringing = float(reconstruct(apodized)[ringing_region].std())
    spread = fwhm(psf(window))
    print(f"width {width:.2f}: ringing {ringing:.4f}, FWHM {spread:.2f} px")

# %%
# The FWHM is estimated on a grid sampled every eighth acquired pixel.
# A narrower transition tends towards a rectangular truncation at 80 %
# of the acquired k-space radius, not towards the unapodized acquisition.

# %%
#
# References
# ----------
#
# .. [#bernstein] Bernstein MA, Fain SB, Riederer SJ. Effect of windowing and
#    zero-filled reconstruction of MRI data on spatial resolution and
#    acquisition strategy. *J Magn Reson Imaging* 14(3):270-280 (2001).
#    https://doi.org/10.1002/jmri.1183
