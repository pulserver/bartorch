r"""
==========================================
Off-resonance correction of spiral imaging
==========================================

Compare multifrequency interpolation (MFI) with model-based time-segmented
reconstruction for correcting off-resonance blurring in a simulated
interleaved spiral acquisition. A known 3 T field map permits direct
comparison with corresponding on-resonance reconstructions.

**Learning objectives**

- Simulate spiral data in a spatially varying off-resonance field.
- Compare multifrequency interpolation with time-segmented model-based
  reconstruction.

**Prerequisites:** lessons 7 and 8,
:doc:`../04-non-cartesian/01-trajectories-and-transforms` and
:doc:`../04-non-cartesian/02-radial-sense`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
import numpy as np
from brainweb_dl import get_mri
from matplotlib.patches import Rectangle
from scipy import ndimage

HZ_PER_PPM_3T = 127.74  # 42.577 MHz/T x 3 T x 1e-6


def brainweb_head(size, fov_mm, slice_mm):
    """A T1-weighted BrainWeb axial slice, its 3 T field map in Hz, and head and brain masks.

    The field is the dipole field of the head's susceptibility distribution
    (air 9.4 ppm above tissue), computed in 3D on a 2 mm grid with B0 along
    the inferior-superior axis, less a second-order shim fitted over the brain.
    """
    fuzzy = get_mri(sub_id=0, contrast="fuzzy")
    coarse = fuzzy[::2, ::2, ::2]
    chi = 9.4 * coarse[..., 0]
    shape = [2 * n for n in chi.shape]
    k = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    k2 = sum(c**2 for c in k)
    k2[0, 0, 0] = 1.0
    kernel = 1 / 3 - k[0] ** 2 / k2
    kernel[0, 0, 0] = 0.0
    inside = tuple(slice(0, n) for n in chi.shape)
    padded = np.zeros(shape)
    padded[inside] = chi
    ppm = np.real(np.fft.ifftn(kernel * np.fft.fftn(padded)))[inside]
    z, y, x = np.meshgrid(*[np.arange(n) - n / 2 for n in chi.shape], indexing="ij")
    shim = [np.ones_like(x), x, y, z, x * y, x * z, y * z, x**2 - y**2, 2 * z**2 - x**2 - y**2]
    brain3d = coarse[..., 1:4].sum(-1) > 0.5
    design = np.stack([term[brain3d] for term in shim], 1)
    coefficients = np.linalg.lstsq(design, ppm[brain3d], rcond=None)[0]
    ppm = ppm - sum(c * term for c, term in zip(coefficients, shim, strict=True))

    t1 = get_mri(sub_id=0, contrast="T1")[slice_mm].astype(np.float32)
    rows, cols = t1.shape
    layers = np.stack(
        [
            t1 / t1.max(),
            ndimage.zoom(ppm[slice_mm // 2], 2, order=1)[:rows, :cols] * HZ_PER_PPM_3T,
            ndimage.binary_fill_holes(
                ndimage.binary_closing(t1 > 0.05 * t1.max(), iterations=3)
            ).astype(np.float32),
            (fuzzy[slice_mm, ..., 1:4].sum(-1) > 0.5).astype(np.float32),
        ]
    )
    side = int(round(fov_mm))  # BrainWeb is at 1 mm
    canvas = np.zeros((4, side, side), dtype=np.float32)
    top, left = (side - rows) // 2, (side - cols) // 2
    canvas[:, top : top + rows, left : left + cols] = layers
    canvas = np.flip(canvas, axis=1)  # anterior at the top
    zoom = size / side
    image, field = (ndimage.zoom(layer, zoom, order=1) for layer in canvas[:2])
    head, brain = (ndimage.zoom(layer, zoom, order=0) > 0.5 for layer in canvas[2:])
    return image.clip(0), np.round(field.clip(-150, 150)), head, brain & head


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def nrmse(estimate, truth):
    """NRMSE over the brain."""
    return float((estimate - truth)[brain].norm() / truth[brain].norm())


def scaled(estimate, truth):
    """The magnitude of ``estimate``, scaled to ``truth`` over the brain."""
    magnitude = estimate.abs()
    return magnitude * (magnitude * truth.abs())[brain].sum() / (magnitude**2)[brain].sum()


ZOOMS = {
    "orbitofrontal": (slice(14, 54), slice(34, 94)),
    "left temporal": (slice(40, 100), slice(8, 48)),
}
COLOURS = {"orbitofrontal": "C1", "left temporal": "C0"}


def boxes(axis):
    for name, (rows, cols) in ZOOMS.items():
        axis.add_patch(
            Rectangle(
                (cols.start, rows.start),
                cols.stop - cols.start,
                rows.stop - rows.start,
                fill=False,
                edgecolor=COLOURS[name],
                linewidth=1.2,
            )
        )


# sphinx_gallery_end_ignore

# %%
# Object and field map
# --------------------
#
# The BrainWeb T1-weighted phantom [#brainweb]_ is an axial slice
# through the orbitofrontal cortex and temporal lobes (128 x 128 over
# a 220 mm FOV). The synthetic field map is obtained from the air-tissue
# susceptibility difference of 9.4 ppm at 3 T using the 3D dipole kernel,
# after subtracting a second-order shim fit within the brain. Offsets are
# rounded to integer Hz, clipped to 150 Hz in magnitude and set to zero
# outside the head mask.
import math

import torch

import bartorch
from bartorch import tools

from bartorch import linop, optim

SIZE, FOV_MM = 128, 220.0

# sphinx_gallery_start_ignore
magnitude, field_map, head, brain = brainweb_head(SIZE, FOV_MM, slice_mm=52)
image = torch.as_tensor(magnitude, dtype=torch.complex64)
field_map = torch.as_tensor(field_map, dtype=torch.float32)
head, brain = torch.as_tensor(head), torch.as_tensor(brain)
field_map = torch.where(head, field_map, 0.0)
ground_truth = (image * head).abs()

for name, region in (("head", head), ("brain", brain)):
    values = field_map[region]
    print(f"field over the {name}: {float(values.min()):+.0f} to {float(values.max()):+.0f} Hz")

figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
show(axes[0], ground_truth / float(ground_truth.max()), "object")
handle = show(
    axes[1],
    torch.where(head, field_map, torch.tensor(float("nan"))),
    "field map at 3 T",
    -120,
    120,
    "RdBu_r",
)
axes[1].contour(brain, levels=[0.5], colors="0.5", linewidths=0.9)
figure.colorbar(handle, ax=axes[1], fraction=0.046, label="off-resonance [Hz]")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The field map highlights the susceptibility variations near air-tissue
# interfaces. An offset of about 42 Hz leads to one cycle of phase during
# a 24 ms readout.
#
# Spiral sampling
# ---------------
#
# Four rotated interleaves of an Archimedean spiral extend to the Nyquist
# radius of the 128 matrix. The 16 turns per interleaf give a radial
# separation of one grid unit between successive turns of the combined
# interleaves. The synthetic time parametrization
#
# .. math::
#
#    t/T = (s^2+0.2s)/1.2,\qquad s = |k|/k_{max},
#
# where :math:`T` is the readout duration, assigns 6000 sample times
# between zero and 24 ms (approximately 4 µs apart). It represents
# nonuniform traversal speed, not a gradient waveform certified to satisfy
# scanner amplitude, slew-rate or raster constraints.
INTERLEAVES, SAMPLES, READOUT_S = 4, 6000, 24e-3
TURNS = SIZE / 2 / INTERLEAVES

sample_time = torch.linspace(0.0, READOUT_S, SAMPLES, dtype=torch.float64)
arm = torch.sqrt(0.01 + 1.2 * sample_time / READOUT_S) - 0.1  # s(t)
rotations = torch.arange(INTERLEAVES)[:, None] / INTERLEAVES
angle = 2 * math.pi * (TURNS * arm + rotations)
radius = SIZE / 2 * arm
trajectory = torch.stack(
    [
        radius * torch.cos(angle),
        radius * torch.sin(angle),
        torch.zeros_like(angle),
    ],
    dim=-1,
).float()
sample_time = sample_time.float()

# %%
# Off-resonance acquisition model
# -------------------------------
#
# Using the simulated phase convention, a voxel at position :math:`r`
# and off-resonance frequency :math:`f` in Hz contributes
# :math:`x(r)e^{-2\pi i k\cdot r}e^{2\pi i f t_k}` to the sample at
# :math:`k` acquired at time :math:`t_k`. Because the field map is
# quantized to integer Hz, summing NUFFTs of its frequency-specific
# components with their corresponding phase factors evaluates this model
# without a time-segmentation approximation. For the reference, use the
# same trajectory with the field term omitted.


def acquire(field):
    samples = torch.zeros(INTERLEAVES, SAMPLES, 1, dtype=torch.complex64)
    for frequency in torch.unique(field[head]):
        part = image * ((field == frequency) & head)
        phase = 2 * math.pi * float(frequency) * sample_time
        accrued = torch.polar(torch.ones(SAMPLES), phase)
        samples += bartorch.nufft(part, trajectory) * accrued[:, None]
    return samples


on_resonance = bartorch.nufft(image * head, trajectory)
off_resonance = acquire(field_map)

# %%
# Density-compensated adjoint reconstruction
# ------------------------------------------
#
# Pipe-Menon density weights from :func:`bartorch.estimate_density`
# compensate the nonuniform sampling density when applying the adjoint
# NUFFT. Ignoring the field map spreads off-resonant point signal over
# a spatially varying PSF. Its structure and extent depend on the
# trajectory and accumulated phase.
kxy = trajectory[..., :2].reshape(-1, 2)
density = bartorch.estimate_density(kxy, (SIZE, SIZE))
density = density.reshape(INTERLEAVES, SAMPLES, 1)


def grid(samples):
    return bartorch.nufft_adjoint(
        samples * density,
        trajectory,
        image_shape=(SIZE, SIZE),
    )


reference = grid(on_resonance)
blurred = grid(off_resonance)

# sphinx_gallery_start_ignore
peak = float(reference.abs()[head].max())
figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
show(axes[0], reference.abs() / peak, "on resonance")
show(axes[1], blurred.abs() / peak, "off resonance")
for axis in axes:
    boxes(axis)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The images show the off-resonance blurring of the scalp and nearby
# brain regions; the marked regions are enlarged in the comparison below.
#
# Multifrequency interpolation
# ----------------------------
#
# Conjugate-phase reconstruction [#noll]_ multiplies each contribution
# to a voxel by the complex conjugate of its predicted off-resonance phase:
#
# .. math::
#
#    \hat x(r) = \sum_k w_k y_k e^{2\pi i k\cdot r}
#                e^{-2\pi i f(r)t_k},
#
# where :math:`w_k` is a density compensation weight. MFI [#man]_
# approximates the demodulation kernel as
#
# .. math::
#
#    e^{-2\pi i f t}\approx\sum_m a_m(f)e^{-2\pi i f_m t},
#
# with coefficients :math:`a_m(f)` and fixed demodulation frequencies
# :math:`f_m`. The demodulated images are combined at each voxel using
# its local field value. Here the readout timing depends only on
# :math:`|k|`, so :class:`~bartorch.tools.ReadoutTiming` can construct
# the radial time map from the first interleaf. The interpolation transfer
# is fitted with :class:`~bartorch.tools.SpiralTransfer`; its automatic
# frequency selection targets the specified RMS transfer error.
timing = tools.ReadoutTiming.from_trajectory(
    trajectory[0, :, :2],
    duration=READOUT_S,
)
band = float(field_map[head].abs().max())
transfer = tools.SpiralTransfer(timing, band=band)
deblurred = transfer.apply(blurred, field_map)

# sphinx_gallery_start_ignore
print(
    f"band +-{band:.0f} Hz: {transfer.terms} demodulation frequencies, "
    f"RMS error of the transfer {transfer.error(timing):.1e}"
)
# sphinx_gallery_end_ignore

# %%
# Time-segmented reconstruction
# -----------------------------
#
# Alternatively, include off resonance in the forward model:
#
# .. math::
#
#    y = \sum_l \operatorname{diag}(b_l) E
#         \operatorname{diag}(c_l)x,
#
# where :math:`E` is the NUFFT and the temporal
# :math:`b_l(t)` and spatial :math:`c_l(r)` coefficients approximate
# :math:`e^{2\pi i f(r)t}` over the field distribution [#sutton]_.
# Construct the operator with :func:`~bartorch.linop.FieldCorrected`
# and solve its normal equations with :func:`~bartorch.optim.cg`.
# This model does not require the field to be locally constant within
# the PSF extent. Additional CG reconstructions omit the field term,
# for data simulated both with and without off resonance.
coils = torch.ones(1, SIZE, SIZE, dtype=torch.complex64)
E = linop.NoncartesianSense(coils, (SIZE, SIZE), traj=trajectory)
A = linop.FieldCorrected(
    E,
    field_map,
    readout_time=sample_time,
    mask=head,
    segments=transfer.terms,
)
model_based = optim.cg(off_resonance[None, ..., 0], A, maxiter=20)
model_uncorrected = optim.cg(off_resonance[None, ..., 0], E, maxiter=20)
model_reference = optim.cg(on_resonance[None, ..., 0], E, maxiter=20)

# %%
# Comparison
# ----------
#
# Each reconstruction is compared by brain-masked NRMSE with an
# on-resonance reconstruction of the same kind. The latter is not identical
# to the phantom because of finite k-space coverage and the reconstruction
# method. Its residual error relative to the phantom is measured separately
# after least-squares amplitude scaling.

# sphinx_gallery_start_ignore
for name, on_resonance_image in (("gridding", reference), ("CG", model_reference)):
    error = nrmse(scaled(on_resonance_image, ground_truth), ground_truth)
    print(f"{name + ', on resonance':23s} {error:.3f} against the object")
print(f"gridding, uncorrected   {nrmse(blurred, reference):.3f}")
print(f"gridding, MFI           {nrmse(deblurred, reference):.3f}")
print(f"CG, uncorrected         {nrmse(model_uncorrected, model_reference):.3f}")
print(f"CG, time-segmented      {nrmse(model_based, model_reference):.3f}")

model_peak = float(model_reference.abs()[head].max())
panels = (
    (reference, peak, "on resonance"),
    (blurred, peak, "uncorrected"),
    (deblurred, peak, f"MFI, {transfer.terms} frequencies"),
    (model_based, model_peak, f"CG, {A.plan.terms} segments"),
)
figure, axes = plt.subplots(2, 2, figsize=(7.2, 7.6))
for axis, (values, scale, title) in zip(axes.flat, panels, strict=True):
    show(axis, values.abs() / scale, title)
    boxes(axis)
plt.show()

for name, region in ZOOMS.items():
    size = (7.4, 5.6) if name == "orbitofrontal" else (6.0, 8.4)
    figure, axes = plt.subplots(2, 2, figsize=size)
    for axis, (values, scale, title) in zip(axes.flat, panels, strict=True):
        show(axis, values.abs()[region] / scale, title)
    figure.suptitle(f"{name} region", color=COLOURS[name])
    plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
for axis, (values, truth, scale, title) in zip(
    axes,
    (
        (deblurred, reference, peak, "MFI"),
        (model_based, model_reference, model_peak, "CG, time-segmented"),
    ),
    strict=True,
):
    difference = torch.where(head, (values.abs() - truth.abs()) / scale, float("nan"))
    handle = show(axis, difference, f"{title} - reference", -0.1, 0.1, "RdBu_r")
    axis.contour(brain, levels=[0.5], colors="0.5", linewidths=0.9)
    axis.contour(head, levels=[0.5], colors="0.5", linewidths=0.9)
figure.colorbar(handle, ax=axes, shrink=0.9, label="difference / peak")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The comparison illustrates the spatially varying intensity residual
# of MFI near steep field gradients, where a local demodulation cannot
# fully invert the acquisition. Time-segmented reconstruction accounts for
# the off-resonance phase in the encoding of each voxel, subject to
# segmentation error, at the cost of an iterative solve.
#
# Demodulation frequencies
# ------------------------
#
# Vary the number of MFI frequencies and compare the RMS transfer error,
# the maximum :math:`\sum_m |a_m(f)|` (an upper bound on the amplification
# of equal bounded errors in the component images), and the residual
# brain NRMSE.
rows = []
for terms in (9, 13, 17, 21, 25):
    trial = tools.SpiralTransfer(timing, band=band, terms=terms)
    corrected = trial.apply(blurred, field_map)
    rows.append((terms, trial, corrected))

# sphinx_gallery_start_ignore
print(f"{'terms':>5}  {'transfer':>8}  {'sum|a|':>6}  {'brain NRMSE':>11}")
for terms, trial, corrected in rows:
    print(
        f"{terms:5d}  {trial.error(timing):8.1e}  {trial.amplification:6.1f}  "
        f"{nrmse(corrected, reference):11.3f}"
    )
# sphinx_gallery_end_ignore

# %%
# Increasing the number of frequencies reduces transfer approximation
# error until numerical conditioning becomes important; the amplification
# bound may grow even when the image error changes little. In this example
# the field map is known exactly. In measured acquisitions errors in the
# field map, temporal evolution, and its spatial resolution also limit
# the correction.

# %%
#
# References
# ----------
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ,
#    Holmes CJ, Evans AC. Design and construction of a realistic digital brain
#    phantom. *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
#
# .. [#noll] Noll DC, Meyer CH, Pauly JM, Nishimura DG, Macovski A. A homogeneity
#    correction method for magnetic resonance imaging with time-varying
#    gradients. *IEEE Trans Med Imaging* 10(4):629-637 (1991).
#    https://doi.org/10.1109/42.108599
#
# .. [#man] Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast
#    off-resonance correction. *Magn Reson Med* 37(5):785-792 (1997).
#    https://doi.org/10.1002/mrm.1910370523
#
# .. [#sutton] Sutton BP, Noll DC, Fessler JA. Fast, iterative image
#    reconstruction for MRI in the presence of field inhomogeneities. *IEEE
#    Trans Med Imaging* 22(2):178-188 (2003).
#    https://doi.org/10.1109/TMI.2002.808360
