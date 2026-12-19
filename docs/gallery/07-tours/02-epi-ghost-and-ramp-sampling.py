r"""
===================================
EPI Nyquist ghost and ramp sampling
===================================

Correct two artifacts of echo-planar imaging (EPI): the Nyquist ghost
caused by phase differences between lines acquired with opposite readout
polarity, and the nonuniform readout sampling produced by sampling along
the gradient ramps. The first example estimates a phase correction from
a simulated three-line navigator; the second constructs a resampling
operator for a known readout trajectory.

**Learning objectives**

- Estimate and correct the phase mismatch between odd and even EPI readouts
  from a navigator.
- Resample ramp-sampled data to a uniform Cartesian grid and assess residual
  ghosting.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    # Transpose BART-image panels for upright anatomical display only.
    handle = axis.imshow(values.T, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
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
# The Nyquist ghost
# ------------------
#
# Under the forward Fourier convention :math:`e^{-2\pi i k_x x}`,
# a positive offset of :math:`\delta` sample intervals in :math:`k_x`
# produces a negative linear phase in hybrid space (image-space coordinates
# along the readout and k-space coordinates along phase encoding), with
# opposite signs for opposite readout polarities. A polarity-dependent
# constant phase can also arise from system imperfections.
#
# The simulation uses a phase :math:`p(-\pi\delta x + \phi_0)` for polarity
# :math:`p=\pm1`, with the normalized readout coordinate :math:`x` and
# the finite-grid slope defined below. Alternation between even and odd
# phase-encoding lines adds a ghost displaced by half the phase-encoding FOV.
# The delay is 0.2 dwell intervals and the constant phase is 0.25 rad.
SIZE = 128
DELAY = 0.2  # dwell times
PHASE_0 = 0.25  # rad
SLOPE = -math.pi * DELAY * (SIZE - 1) / SIZE  # rad over u in [-1, 1]

kspace = bt.phantom(SIZE, kspace=True, coils=8)[:, 0]  # (coils, ky, kx)

# sphinx_gallery_start_ignore
hybrid = bartorch.fft(kspace, axes=(-1,), inverse=True, unitary=True)
u = torch.linspace(-1.0, 1.0, SIZE)


def acquire(row, polarity):
    """One readout of polarity +1 or -1, digitised in the order it was played."""
    phase = polarity * (SLOPE * u + PHASE_0)
    delayed = row * torch.polar(torch.ones(SIZE), phase)
    line = bartorch.fft(delayed, axes=(-1,), unitary=True)
    return torch.flip(line, [-1]) if polarity < 0 else line


# sphinx_gallery_end_ignore

# %%
# Store each line in ADC acquisition order, with a Boolean indicating
# negative readout polarity. :class:`~bartorch.tools.EpiPhaseCorrection` uses
# this representation when reversing the samples and applying the phase
# correction.
train = []
for ky in range(SIZE):
    reversed_line = ky % 2 == 1
    polarity = -1 if reversed_line else 1
    train.append((acquire(hybrid[:, ky], polarity), reversed_line))

# %%
# The navigator
# -------------
#
# Three consecutive navigator lines have alternating polarity and no
# phase-encoding blips. Reverse the middle line to align its k-space
# coordinates with those of the outer two. The signal-weighted polynomial
# fit in :class:`~bartorch.tools.EpiPhaseCorrection` estimates the phase of
# the forward lines relative to the reversed line, combined across coils.
# This assumes a common navigator signal and no intervening changes in the
# object.
centre = hybrid[:, SIZE // 2]
navigator = [
    acquire(centre, 1),
    torch.flip(acquire(centre, -1), [-1]),
    acquire(centre, 1),
]

phase_correction = bt.EpiPhaseCorrection(navigator)
fit = phase_correction.coefficients
constant, slope = float(fit[0]), float(fit[1])
print(f"fitted     constant {constant:+.3f}  linear {slope:+.3f} rad")
print(f"impressed  constant {2 * PHASE_0:+.3f}  linear {2 * SLOPE:+.3f} rad")

# %%
# The fitted phase difference is twice the simulated phase of a forward
# line, since each polarity carries an opposite phase.
#
# The correction
# --------------
#
# :class:`~bartorch.tools.EpiPhaseCorrection` reorders the negative-polarity
# lines and applies the estimated phase difference to them. The phase
# common to all corrected lines does not affect the magnitude image.
# Omitting the fit provides a comparison with sample reordering alone.
reorder = bt.EpiPhaseCorrection.from_coefficients()
ghosted_lines = [reorder(line, reversed=reverse) for line, reverse in train]
corrected_lines = [phase_correction(line, reversed=reverse) for line, reverse in train]


def reconstruct(lines):
    stacked = torch.stack(lines, dim=1)  # (coils, ky, kx)
    coil_images = bartorch.ifft(stacked, axes=(-2, -1), unitary=True)
    return bartorch.rss(coil_images, axes=(0,)).abs()


ideal = reconstruct([kspace[:, ky] for ky in range(SIZE)])
ghosted = reconstruct(ghosted_lines)
corrected = reconstruct(corrected_lines)

# %%
# Measure residual ghosting as the ratio of mean signal outside the object
# to mean signal inside it, using masks from the unaffected reference.

# sphinx_gallery_start_ignore
inside = ideal > 0.05 * ideal.max()
outside = ideal < 0.01 * ideal.max()


def ghost_to_signal(image):
    return float(image[outside].mean() / image[inside].mean())


for name, image in (
    ("delay-free", ideal),
    ("flipped only", ghosted),
    ("corrected", corrected),
):
    print(
        f"{name:>12}: ghost-to-signal {100 * ghost_to_signal(image):5.2f} %, "
        f"NRMSE {nrmse(image, ideal):.1e}"
    )

peak = float(ideal.max())
figure, axes = plt.subplots(1, 3, figsize=(7.8, 3.0))
for axis, (values, title) in zip(
    axes,
    ((ideal, "delay-free"), (ghosted, "flipped only"), (corrected, "corrected")),
):
    show(axis, values / peak, title, 0, 0.3)
plt.show()

readout = bartorch.fft(torch.stack(navigator), axes=(-1,), inverse=True, unitary=True)
cross = (0.5 * (readout[0] + readout[2]) * readout[1].conj()).sum(0)
keep = (cross.abs() > 0.1 * cross.abs().max()).numpy()
fitted = (fit[0] + fit[1] * u.double()).numpy()
figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
axes[0].plot(u[keep], torch.angle(cross)[keep], ".", color="C7")
axes[0].plot(u, fitted, color="C0")
axes[0].set_xlabel("readout coordinate u")
axes[0].set_ylabel("odd/even phase [rad]")
axes[0].set_title("navigator phase: dots, fit: line", fontsize=11)
column = SIZE // 2
axes[1].semilogy(ideal[:, column] / peak + 1e-6, color="C7", linewidth=3.0, label="delay-free")
axes[1].semilogy(ghosted[:, column] / peak + 1e-6, color="C1", label="flipped only")
axes[1].semilogy(corrected[:, column] / peak + 1e-6, "--", color="C0", label="corrected")
axes[1].set_ylim(1e-3, 3)
axes[1].set_xlabel("phase-encoding index")
axes[1].set_title("central column")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The magnitude images emphasize the ghost half a FOV away in the
# phase-encoding direction. The navigator determines the simulated
# first-order phase exactly; the remaining background signal includes
# truncation ringing. Real acquisitions can contain higher-order or
# line-dependent errors that a single first-order fit cannot remove.
#
# Ramp sampling
# -------------
#
# A trapezoidal readout gradient produces the trajectory
#
# .. math::
#
#    k_x(t) = k_x(0) + \bar\gamma \int_0^t G_x(\tau)\,d\tau,
#
# where :math:`\bar\gamma` is the gyromagnetic ratio in Hz/T; :math:`k_x`
# is in cycles per unit length. Uniform time sampling gives more densely
# spaced k-space coordinates on the gradient ramps than on the plateau.
#
# :class:`~bartorch.linop.RampResampling` [#bruder]_ constructs a
# regularized least-squares inverse of the sampled Fourier encoding, followed
# by a Fourier transform at the desired target positions. Its support is
# the image extent in pixels along the readout. The trajectory below uses
# cycles per pixel, with 160 samples and a 64-pixel support. The ramp
# duration is 30 % of the ADC window on each side.
SUPPORT, SAMPLES = 64, 160
RAMP = 0.3

time = torch.linspace(0.0, 1.0, SAMPLES, dtype=torch.float64)
gradient = torch.clamp(torch.minimum(time / RAMP, (1 - time) / RAMP), 0, 1)
sampled_at = torch.cumsum(gradient, 0)
sampled_at = sampled_at - sampled_at.mean()
sampled_at = 0.5 * sampled_at / sampled_at.abs().max()
uniform_at = torch.arange(SAMPLES, dtype=torch.float64) / SAMPLES - 0.5

# sphinx_gallery_start_ignore
import numpy as np

profile = torch.zeros(SUPPORT, dtype=torch.complex128)
profile[16:48] = torch.linspace(0.3, 1.0, 32) * torch.exp(1j * torch.linspace(0.0, 2.0, 32))
pixels = (torch.arange(SUPPORT) - SUPPORT // 2).double()


def encode(positions):
    return torch.exp(-2j * math.pi * torch.outer(positions, pixels)) @ profile


figure, axis = plt.subplots(figsize=(7.2, 3.2))
axis.plot(time, gradient, color="C7", label="$G_x / G_{max}$")
axis.plot(time, 2 * sampled_at, color="C0", label="$k_x / k_{max}$, sampled")
axis.plot(time, 2 * uniform_at, "--", color="C1", label="$k_x / k_{max}$, uniform")
axis.set_xlabel("time in the ADC window")
axis.set_title("trapezoidal readout gradient")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# The sampled trajectory is nonlinear on the ramps and linear on the
# plateau. The simulated measurements and reference are the discrete Fourier
# transform of the same 64-pixel profile evaluated at the sampled and
# uniform coordinates. The resampling matrix is independent of the line
# data and can therefore be reused across a train with the same trajectory.
measured, truth = encode(sampled_at), encode(uniform_at)

operator = bartorch.linop.RampResampling(sampled_at, uniform_at, SUPPORT).matrix
resampled = measured.to(torch.complex64) @ operator.T

# %%
# Compare with linear interpolation in k-space. In cycles per pixel,
# the maximum adjacent sample spacing multiplied by the object support is
# a useful check against the nominal Nyquist interval; also check that the
# sampled Fourier system has adequate rank and conditioning.
step = float(torch.diff(sampled_at).max()) * SUPPORT
print(f"largest step x support: {step:.2f}")

# sphinx_gallery_start_ignore
resampled = resampled.to(torch.complex128)
linear = torch.complex(
    torch.from_numpy(np.interp(uniform_at, sampled_at, measured.real)),
    torch.from_numpy(np.interp(uniform_at, sampled_at, measured.imag)),
)


def image_profile(samples):
    return torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(samples))).abs()


for name, estimate in (
    ("band-limited resampling", resampled),
    ("linear interpolation", linear),
):
    error = nrmse(image_profile(estimate), image_profile(truth))
    print(f"{name:>24}: image NRMSE {error:.1e}")

figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
position = torch.arange(SAMPLES) - SAMPLES // 2
reference = image_profile(truth)
axes[0].plot(position, reference, color="C7", linewidth=3.0, label="uniform")
axes[0].plot(position, image_profile(resampled), color="C0", label="resampled")
axes[0].plot(position, image_profile(linear), "--", color="C1", label="linear")
axes[0].set_xlim(-50, 50)
axes[0].set_xlabel("pixel")
axes[0].set_title("image profile")
for estimate, colour, style in ((resampled, "C0", "-"), (linear, "C1", "--")):
    axes[1].semilogy(
        position,
        (image_profile(estimate) - reference).abs() / reference.max() + 1e-9,
        style,
        color=colour,
    )
axes[1].set_xlim(-80, 80)
axes[1].set_ylim(1e-8, 1)
axes[1].set_xlabel("pixel")
axes[1].set_title("|error| / peak")
figure.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper")
plt.show()
# sphinx_gallery_end_ignore

# %%
# In this noise-free, oversampled simulation, the Fourier-model resampling
# has substantially smaller error than linear interpolation. This accuracy
# depends on the support model, sample positions, conditioning and
# regularization. A gap larger than the nominal Nyquist interval is a
# warning of potential aliasing or poor conditioning rather than a universal
# criterion for nonuniform finite-dimensional inversion.
#
# Readout delay
# -------------
#
# Vary the simulated delay and repeat the navigator-based correction.
for delay in (0.1, 0.5, 1.0):
    SLOPE = -math.pi * delay * (SIZE - 1) / SIZE
    lines = []
    for ky in range(SIZE):
        polarity = -1 if ky % 2 else 1
        lines.append((acquire(hybrid[:, ky], polarity), polarity < 0))
    navigator = [
        acquire(centre, 1),
        torch.flip(acquire(centre, -1), [-1]),
        acquire(centre, 1),
    ]
    correction = bt.EpiPhaseCorrection(navigator)
    before = ghost_to_signal(
        reconstruct([reorder(line, reversed=reverse) for line, reverse in lines])
    )
    after = ghost_to_signal(
        reconstruct([correction(line, reversed=reverse) for line, reverse in lines])
    )
    print(f"delay {delay:.1f}: {100 * before:5.2f} % -> {100 * after:5.2f} %")

# %%
# For this simulation the first-order model remains appropriate as the
# delay changes. Add a quadratic phase term to the simulated readouts
# to evaluate the residual when the phase model has insufficient order.

# %%
#
# References
# ----------
#
# .. [#bruder] Bruder H, Fischer H, Reinfelder HE, Schmitt F. Image
#    reconstruction for echo planar imaging with nonequidistant k-space
#    sampling. *Magn Reson Med* 23(2):311-323 (1992).
#    https://doi.org/10.1002/mrm.1910230211
