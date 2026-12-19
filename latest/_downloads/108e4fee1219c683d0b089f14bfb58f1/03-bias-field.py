r"""
==================
Receive bias field
==================

Estimate the receive bias field of a root-sum-of-squares (RSS) MR image
using N4 [#tustison]_ through
:class:`bartorch.tools.BiasFieldCorrection`. A simulated head image and
receive array provide a reference image and known bias field for
measuring the effects of the mask, downsampling and field strength on
the correction.

**Learning objectives**

- Estimate the multiplicative receive bias field with N4.
- Measure intensity uniformity and compare the estimated field with the
  simulated reference.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
import numpy as np
from brainweb_dl import get_mri
from scipy import ndimage


def brainweb_slice(size, fov_mm, slice_mm):
    """A T1-weighted BrainWeb axial slice, and its brain, white- and grey-matter masks."""
    t1 = get_mri(sub_id=0, contrast="T1")[slice_mm].astype(np.float32)
    fuzzy = get_mri(sub_id=0, contrast="fuzzy")[slice_mm]
    rows, cols = t1.shape
    side = int(round(fov_mm))  # BrainWeb is at 1 mm
    canvas = np.zeros((4, side, side), dtype=np.float32)
    top, left = (side - rows) // 2, (side - cols) // 2
    canvas[:, top : top + rows, left : left + cols] = [
        t1 / t1.max(),
        fuzzy[..., 1:4].sum(-1),
        fuzzy[..., 3],
        fuzzy[..., 2],
    ]
    canvas = np.flip(canvas, axis=1)  # anterior at the top
    image, brain, white, grey = (ndimage.zoom(c, size / side, order=1) for c in canvas)
    return image.clip(0), brain > 0.5, white > 0.9, grey > 0.9


def show(axis, values, title, vmin=0.0, vmax=1.0, cmap="gray"):
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    axis.set_title(title)
    axis.set_axis_off()
    return handle


def variation(values, region):
    """Coefficient of variation over ``region``."""
    return float(values[region].std() / values[region].mean())


def agreement(estimate, bias):
    """Median of estimate / truth over the brain, and the fraction within 10 %."""
    ratio = (estimate / estimate[brain].mean() / bias)[brain]
    return float(ratio.median()), float(((ratio - 1).abs() < 0.1).float().mean())


# sphinx_gallery_end_ignore
import torch

import bartorch
import bartorch.tools as bt


# %%
# The object
# ----------
#
# The BrainWeb T1-weighted phantom [#brainweb]_ is an axial slice through
# the lateral ventricles on a 128 x 128 grid with a 220 mm FOV.
# Tissue probability maps identify voxels containing at least 90 % white
# or grey matter for evaluating signal uniformity.
SIZE, FOV_MM = 128, 220.0

# sphinx_gallery_start_ignore
image, brain, white, grey = (torch.as_tensor(a) for a in brainweb_slice(SIZE, FOV_MM, 90))
# sphinx_gallery_end_ignore

# %%
# Receive sensitivity modulation
# ------------------------------
#
# The simulated receive array uses six elements of BART's eight-element head
# coil; two anterior elements are excluded. For coil sensitivity
# :math:`S_c` and noiseless object :math:`x`, the RSS coil combination
# is
#
# .. math::
#
#    \left(\sum_c |S_c x|^2\right)^{1/2}
#    = |x|B,\qquad B = \left(\sum_c |S_c|^2\right)^{1/2}.
#
# The smooth multiplicative field :math:`B` makes otherwise similar tissue
# intensities depend on position. Independent complex Gaussian noise in the
# coil images produces a noncentral-chi distribution in the RSS magnitude
# image, including a positive noise floor in the background.


def shaded_image(elements):
    grid = bt.grid(size=(SIZE, SIZE, 1))
    sensitivities = bt.coils(grid=grid, first_channels=8)[elements, 0]
    bias = bartorch.rss(sensitivities, axes=(0,)).abs()
    sensitivities = sensitivities / bias[brain].mean()
    coil_images = bt.noise(sensitivities * image, variance=1e-4, seed=3)
    shaded = bartorch.rss(coil_images, axes=(0,)).abs()
    return shaded, bias / bias[brain].mean()


shaded, bias = shaded_image([0, 1, 2, 5, 6, 7])

# sphinx_gallery_start_ignore
low, high = bias[brain].quantile(0.02), bias[brain].quantile(0.98)
print(f"bias field over the brain: {float(low):.2f} to {float(high):.2f} (2nd to 98th percentile)")
# sphinx_gallery_end_ignore

# %%
# N4 correction
# -------------
#
# N4 estimates a smooth additive field in the log-intensity image by
# iteratively sharpening its intensity histogram and fitting cubic B-splines
# to the estimated log-bias field on successively refined control-point
# grids. No explicit coil sensitivities are required; the method assumes
# a slowly varying field and sufficient intensity structure within the mask.
#
# Downsampling by a factor of two leaves a 64 x 64 fitting grid. Request
# the estimated bias field as well as the corrected image.
correction = bt.BiasFieldCorrection(shaded, shrink_factor=2)
corrected, estimate = correction.corrected, correction.field

# %%
# Measure tissue signal uniformity with the coefficient of variation
# (standard deviation divided by the mean). The reference coefficients
# are nonzero because partial-volume voxels contribute to the tissue masks.

# sphinx_gallery_start_ignore
for name, values in (
    ("object", image),
    ("shaded", shaded),
    ("N4-corrected", corrected),
):
    contrast = values[white].mean() / values[grey].mean()
    print(
        f"{name:13s} coefficient of variation: "
        f"white matter {variation(values, white):.3f}, "
        f"grey matter {variation(values, grey):.3f}; "
        f"white/grey {float(contrast):.2f}"
    )
# sphinx_gallery_end_ignore

# %%
# The tissue-class statistics quantify the improvement in uniformity and
# any change in white/grey contrast. The bias field is only identifiable
# up to a global multiplicative constant, so normalize the true and
# estimated fields to unit brain mean before comparing them.
estimate = estimate / estimate[brain].mean()

# sphinx_gallery_start_ignore
median, within = agreement(estimate, bias)
print(
    f"estimated / true field over the brain: median {median:.3f}, "
    f"within 10 % in {100 * within:.0f} % of the voxels"
)

COLUMN = 64
filled = torch.as_tensor(ndimage.binary_fill_holes(brain.numpy()))
nan = torch.tensor(float("nan"))
rows = torch.arange(SIZE) * FOV_MM / SIZE
COLOURS = {"object": "C7", "shaded": "C1", "N4-corrected": "C0"}


def normalised(values):
    return values / values[white].mean()


WINDOW = (0.2, 1.3)
tissue = filled & (image > 0.2)


def relative_profile(axis, values, **style):
    ratio = normalised(values) / normalised(image)
    axis.plot(rows, torch.where(tissue, ratio, nan)[:, COLUMN], **style)


def field_profile(axis, true, estimated):
    axis.plot(
        rows,
        torch.where(filled, true, nan)[:, COLUMN],
        color="C7",
        linewidth=3.0,
        label="true field",
    )
    axis.plot(
        rows,
        torch.where(filled, estimated, nan)[:, COLUMN],
        color="C0",
        linewidth=1.4,
        label="N4 field",
    )
    axis.set_xlabel("anterior to posterior [mm]")
    axis.set_ylabel("field / brain mean")
    axis.set_title("field on the line")


panels = ((image, "object"), (shaded, "shaded"), (corrected, "N4-corrected"))
figure, axes = plt.subplots(1, 3, figsize=(7.8, 3.0))
for axis, (values, title) in zip(axes, panels):
    show(axis, normalised(values), title, *WINDOW)
    axis.axvline(COLUMN, color="C0", linewidth=1.0, linestyle="--")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
for axis, (values, title) in zip(axes, ((bias, "true field"), (estimate, "N4 estimate"))):
    handle = show(axis, torch.where(filled, values, nan), title, 0.4, 1.4, "magma")
figure.colorbar(handle, ax=axes, shrink=0.9, label="field / brain mean")
plt.show()

figure, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
for values, title in panels[1:]:
    relative_profile(axes[0], values, color=COLOURS[title], label=title, linewidth=1.4)
axes[0].axhline(1.0, color="C7", linewidth=1.0, linestyle=":")
axes[0].set_xlabel("anterior to posterior [mm]")
axes[0].set_ylabel("image / object")
axes[0].set_title("image / object on the line")
field_profile(axes[1], bias, estimate)
for axis in axes:
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
plt.show()

figure, axis = plt.subplots(figsize=(7.2, 3.2))
bins = torch.linspace(0, 1.6, 81)
for values, title in panels:
    counts = torch.histc(normalised(values)[brain], bins=80, min=0, max=1.6)
    axis.step(bins[:-1], counts, where="post", color=COLOURS[title], label=title, linewidth=1.4)
axis.set_xlabel("signal / white-matter mean")
axis.set_ylabel("voxels in the brain")
axis.set_title("intensity histogram of the brain")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# All images are scaled by their white-matter mean. The frontal region of
# the uncorrected image is darker than the posterior region, and the white
# and grey matter intensity distributions overlap. N4 reduces this variation.
# The profile and normalized field difference show the residual bias at the
# frontal pole.
#
# Mask selection
# --------------
#
# The bias field is fitted over a mask. By default the mask comes from Otsu
# thresholding. Compare it with a whole-head mask and a brain-only mask
# derived from the synthetic tissue maps.

# sphinx_gallery_start_ignore
head = ndimage.binary_fill_holes(shaded > 0.02 * shaded.max())
# sphinx_gallery_end_ignore
masks = {"Otsu": None, "head": torch.as_tensor(head), "brain": brain}
for name, mask in masks.items():
    trial = bt.BiasFieldCorrection(shaded, mask=mask, shrink_factor=2).corrected
    spread = variation(trial, white)
    print(f"{name:5s} mask: white-matter variation {spread:.3f}")

# %%
# The skull and scalp introduce additional intensity classes into the
# histogram used for estimating the field. The class-specific statistics
# indicate the effect of mask selection for this example.
#
# Residual bias
# -------------
#
# Retain only the four posterior receive elements to increase the spatial
# range of the receive bias field.
steep, steep_bias = shaded_image([0, 1, 6, 7])
steep_fit = bt.BiasFieldCorrection(steep, shrink_factor=2)
steep_corrected, steep_estimate = steep_fit.corrected, steep_fit.field

# sphinx_gallery_start_ignore
low, high = steep_bias[brain].quantile(0.02), steep_bias[brain].quantile(0.98)
median, within = agreement(steep_estimate, steep_bias)
print(f"four posterior elements: field {float(low):.2f} to {float(high):.2f}")
print(
    f"white-matter variation: shaded {variation(steep, white):.3f}, "
    f"N4-corrected {variation(steep_corrected, white):.3f}; "
    f"estimate within 10 % in {100 * within:.0f} % of the voxels"
)

figure, axes = plt.subplots(1, 3, figsize=(7.8, 2.9), width_ratios=(1, 1, 1.25))
for axis, (values, title) in zip(axes, ((steep, "shaded"), (steep_corrected, "N4-corrected"))):
    show(axis, normalised(values), title, *WINDOW)
    axis.axvline(COLUMN, color="C0", linewidth=1.0, linestyle="--")
field_profile(axes[2], steep_bias, steep_estimate / steep_estimate[brain].mean())
axes[2].set_xlabel("A to P [mm]")
figure.legend(*axes[2].get_legend_handles_labels(), loc="outside lower center", ncol=2)
plt.show()
# sphinx_gallery_end_ignore

# %%
# A rapidly varying or very low sensitivity can leave residual bias; in the
# frontal brain in this configuration the estimated field is too large.
#
# A smooth spatial variation attributable to anatomy or transmit
# inhomogeneity may also be interpreted as a bias field by N4. SENSE with
# correctly scaled physical receive sensitivities can estimate the
# unmodulated object, but normalizing sensitivity maps to unit RSS
# absorbs the RSS receive field into the reconstructed image. Hence a
# SENSE image with conventionally normalized maps may still require
# bias-field correction. N4 cannot distinguish receive from transmit or
# intrinsic tissue intensity variation.
#
# Downsampling
# ------------
#
# Compare N4 fitting-grid resolutions by varying ``shrink_factor``.
# Coarser fitting reduces computation but also the number of tissue voxels
# available to determine the field.
for shrink in (1, 2, 4, 8):
    trial = bt.BiasFieldCorrection(shaded, shrink_factor=shrink).corrected
    spread = variation(trial, white)
    print(f"shrink_factor {shrink}: white-matter variation {spread:.3f}")

# %%
# The coarsest fitting grid has only 16 x 16 voxels. Compare the
# white-matter coefficient of variation for each grid rather than assuming
# that additional downsampling is harmless.

# %%
#
# References
# ----------
#
# .. [#tustison] Tustison NJ, Avants BB, Cook PA, Zheng Y, Egan A, Yushkevich PA,
#    Gee JC. N4ITK: improved N3 bias correction. *IEEE Trans Med Imaging*
#    29(6):1310-1320 (2010). https://doi.org/10.1109/TMI.2010.2046908
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ,
#    Holmes CJ, Evans AC. Design and construction of a realistic digital brain
#    phantom. *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
