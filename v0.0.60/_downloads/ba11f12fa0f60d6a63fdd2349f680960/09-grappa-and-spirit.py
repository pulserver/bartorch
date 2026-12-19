r"""
============================================
GRAPPA, SPIRiT, POCSENSE and SENSE unfolding
============================================

Compare GRAPPA [#grappa]_, SPIRiT [#spirit]_, POCSENSE [#pocsense]_
and iterative SENSE on simulated accelerated Cartesian data. GRAPPA
and SPIRiT use kernels fitted to multicoil calibration k-space rather
than explicit sensitivity maps. POCSENSE and SENSE use maps estimated
by ESPIRiT. In addition, compare the noniterative SENSE solution on a
strictly periodic sampling lattice.

**Learning objectives**

- Calibrate GRAPPA and SPIRiT kernels from the autocalibration region.
- Compare kernel-based, sensitivity-based and direct periodic-lattice
  reconstructions.

**Prerequisites:** lessons 2 and 3,
:doc:`../01-basics/02-from-kspace-to-image` and
:doc:`../02-parallel-imaging/01-coil-calibration`.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt

WIDTH = 7.8  # inches, the width of the documentation column at 110 dpi


def panels(columns, rows=1, width=WIDTH):
    """A row (or grid) of frameless square image panels."""
    side = width / columns
    figure, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(width, rows * (side + 0.35) + 0.2)
    )
    for axis in axes.flat:
        axis.set_axis_off()
    return figure, axes


# sphinx_gallery_end_ignore

# %%
# Acquisition
# -----------
#
# Sample every third phase-encoding line of an analytical phantom
# observed by eight simulated coils. Retain 24 central autocalibration
# lines and add complex Gaussian noise. Use a matrix size divisible by
# three so the periodic lattice is compatible with the discrete Fourier
# grid used by the direct unfolding comparison.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import apps, linop, optim

SIZE = 126
COILS = 8
ACCELERATION = 3
CALIBRATION = 24

full = bt.phantom(SIZE, kspace=True, coils=COILS)[:, 0]  # (coils, y, x)
full = bt.noise(full, variance=1e-4 * float(full.abs().max()) ** 2, seed=3)
lattice = torch.zeros(SIZE, dtype=torch.bool)
lattice[::ACCELERATION] = True
centre = slice(SIZE // 2 - CALIBRATION // 2, SIZE // 2 + CALIBRATION // 2)
acquired = lattice.clone()
acquired[centre] = True
mask = acquired[:, None].expand(SIZE, SIZE)
measured = full * mask
reference = bartorch.rss(bartorch.ifft(full, axes=(-2, -1)), axes=(0,))
print(f"{int(acquired.sum())} of {SIZE} lines acquired")

# %%
# GRAPPA
# ------
#
# :class:`bartorch.linop.Grappa` fits and applies kernels for the sampling
# lattice. Replace the interpolated central lines with their measured values.
calibration = full[:, centre]
fill = linop.Grappa(calibration, lattice[:, None].expand(SIZE, SIZE), kernel_size=5)
filled = fill(full * lattice[:, None])
filled[:, centre] = full[:, centre]
grappa_image = bartorch.rss(bartorch.ifft(filled, axes=(-2, -1)), axes=(0,))

# %%
# SPIRiT
# ------
#
# SPIRiT reconstructs coil k-space :math:`k` by matching measured
# samples and enforcing a convolutional self-consistency operator
# :math:`G` fitted to calibration data:
#
# .. math::
#
#    \hat k = \arg\min_k \lVert Pk-y\rVert_2^2
#       +\lambda\lVert (G-I)k\rVert_2^2,
#
# where :math:`P` retains measured samples. Both terms are quadratic;
# solve with :func:`bartorch.optim.cg` and a
# :class:`bartorch.optim.Tikhonov` penalty using the consistency operator
# :func:`bartorch.linop.SPIRiT`.
consistency = linop.SPIRiT(calibration, (SIZE, SIZE), kernel_size=5)
sampling = linop.Diagonal(mask.expand(COILS, SIZE, SIZE).to(torch.complex64), (COILS, SIZE, SIZE))
spirit = optim.cg(measured, sampling, terms=optim.Tikhonov(1.0, operator=consistency), maxiter=50)
spirit_image = bartorch.rss(bartorch.ifft(spirit, axes=(-2, -1)), axes=(0,))

# %%
# POCSENSE and SENSE
# ------------------
#
# Estimate coil sensitivity maps from the same calibration region.
# :func:`bartorch.apps.pocsense` alternates projections onto the
# measured data and sensitivity-compatible coil images, returning coil
# k-space. :func:`bartorch.apps.pics` solves the reconstruction in
# image space.
maps = bt.ecalib(measured[:, None], maps=1, calib_size=CALIBRATION)[:, 0]
pocs = apps.pocsense(measured[:, None], maps, maxiter=50)[:, 0]
pocs_image = bartorch.rss(bartorch.ifft(pocs, axes=(-2, -1)), axes=(0,))
sense_image = apps.pics(measured[:, None], maps, l2=0.001, maxiter=30).abs()

# %%
# Direct SENSE unfolding
# ----------------------
#
# On a period-three lattice (without the additional ACS lines in the
# reconstruction), the Tikhonov-regularized SENSE problem separates by
# aliasing sets of three voxels spaced one third of the FOV apart.
# :class:`bartorch.apps.SenseUnfolding` precomputes the corresponding
# small-system inverses. This gives the converged least-squares solution
# on that lattice without iterations.
unfold = apps.SenseUnfolding(maps, lattice[:, None].expand(SIZE, SIZE), 0.001)
assert unfold.periods == (ACCELERATION, 1)
unfolded_image = unfold(full * lattice[:, None]).abs()

results = {
    "GRAPPA": grappa_image,
    "SPIRiT": spirit_image,
    "POCSENSE": pocs_image,
    "SENSE": sense_image,
    "SENSE, closed form": unfolded_image,
}
for name, image in results.items():
    print(f"{name:>9}: NRMSE {bt.nrmse(reference.abs(), image.abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(6)
peak = float(reference.abs().max())
# Transpose BART-image panels for upright anatomical display only.
axes[0, 0].imshow(reference.abs().T, origin="upper", cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("fully sampled")
for axis, (name, image) in zip(axes[0, 1:], results.items()):
    image = image.abs()
    image = image * float((image * reference.abs()).sum() / (image * image).sum())
    axis.imshow(image.T, origin="upper", cmap="gray", vmin=0, vmax=peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the five images with a fully sampled RSS reconstruction after
# least-squares amplitude scaling. GRAPPA and SPIRiT use no explicit
# sensitivity maps. The direct SENSE reconstruction uses fewer imaging
# samples than the others, since the additional ACS lines are used only
# to estimate the sensitivities.
#
# References
# ----------
#
# .. [#grappa] Griswold MA, Jakob PM, Heidemann RM, et al. Generalized
#    autocalibrating partially parallel acquisitions (GRAPPA). *Magn Reson
#    Med* 47(6):1202-1210 (2002).
# .. [#spirit] Lustig M, Pauly JM. SPIRiT: iterative self-consistent parallel
#    imaging reconstruction from arbitrary k-space. *Magn Reson Med*
#    64(2):457-471 (2010).
# .. [#pocsense] Samsonov AA, Kholmovski EG, Parker DL, Johnson CR. POCSENSE:
#    POCS-based reconstruction for sensitivity encoded magnetic resonance
#    imaging. *Magn Reson Med* 52(6):1397-1406 (2004).
