"""
============================================
GRAPPA, SPIRiT, POCSENSE and SENSE unfolding
============================================

In this tour you reconstruct one undersampled Cartesian scan by three methods
that work on the coil k-space rather than on the image: GRAPPA, SPIRiT and
POCSENSE. You compare them with the SENSE reconstruction of the course, and
with SENSE solved in closed form on a periodic pattern.

SENSE needs explicit coil sensitivities. GRAPPA [#grappa]_ needs none: it
fits, on the fully sampled calibration lines, the weights that predict a
missing sample of every coil from the acquired samples around it, and applies
them across k-space. SPIRiT [#spirit]_ fits a kernel that predicts every
sample, acquired or not, from its neighbourhood, and solves for the k-space
that agrees with both that kernel and the data. POCSENSE [#pocsense]_
alternates projections onto the measured samples and onto the range of the
coil sensitivities.

Prerequisites: lessons 2 and 3,
:doc:`../01-basics/02-from-kspace-to-image` and
:doc:`../02-parallel-imaging/01-coil-calibration`.

**Learning objectives**

- Fit GRAPPA kernels on a calibration region with
  :func:`bartorch.tools.grappa_kernel` and fill the skipped lines with
  :func:`bartorch.tools.grappa`.
- Fit a SPIRiT kernel with :func:`bartorch.tools.spirit_kernel` and solve the
  SPIRiT problem by conjugate gradients with
  :func:`bartorch.linop.spirit_consistency` as a quadratic penalty.
- Reconstruct with :func:`bartorch.apps.pocsense`.
- Solve SENSE in closed form on a periodic pattern with
  :class:`bartorch.apps.SenseUnfolding`.
- Compare the four with iterative SENSE on the same data.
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
# An analytical phantom seen by eight coils, sampled at every third
# phase-encoding line plus 24 central calibration lines, with noise.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import apps, linop, optim

SIZE = 128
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
# The lattice repeats a cell of three lines with the first acquired.
# :func:`bartorch.tools.grappa_kernel` fits one kernel for each skipped
# position of the cell on the calibration lines, and
# :func:`bartorch.tools.grappa` applies them to the lattice samples. The
# calibration lines are then put back in place of their GRAPPA estimates.
cell = torch.tensor([[True], [False], [False]])
calibration = full[:, centre]
kernels = bt.grappa_kernel(calibration, cell, size=5)
filled = bt.grappa(full * lattice[:, None], kernels, cell)
filled[:, centre] = full[:, centre]
grappa_image = bartorch.rss(bartorch.ifft(filled, axes=(-2, -1)), axes=(0,))

# %%
# - ``kernels`` holds one ``(position, offsets, weights)`` entry per skipped
#   line of the cell, two here.
# - ``filled`` is the coil k-space with every line present; the coils are
#   combined by root sum of squares, as for a fully sampled scan.
#
# SPIRiT
# ------
#
# SPIRiT looks for the coil k-space :math:`k` that matches the measured
# samples and is consistent with its kernel :math:`G`:
#
# .. math::
#
#    \hat k = \arg\min_k \lVert P k - y \rVert_2^2 + \lambda \lVert (G - I) k \rVert_2^2.
#
# :math:`P` keeps the acquired samples. Both terms are quadratic, so
# :func:`bartorch.optim.cg` solves the problem with the consistency term as a
# :class:`bartorch.optim.Tikhonov` penalty.
kernel = bt.spirit_kernel(calibration, size=5)
consistency = linop.spirit_consistency(kernel, (SIZE, SIZE))
sampling = linop.Diagonal(mask.expand(COILS, SIZE, SIZE).to(torch.complex64), (COILS, SIZE, SIZE))
spirit = optim.cg(measured, sampling, terms=optim.Tikhonov(1.0, operator=consistency), maxiter=50)
spirit_image = bartorch.rss(bartorch.ifft(spirit, axes=(-2, -1)), axes=(0,))

# %%
# - ``kernel`` is ``(coils, coils, 5, 5)``: every coil's sample from the 5 x 5
#   neighbourhood in all coils, the centre excluded.
# - ``consistency`` is :math:`G - I` on ``(coils, y, x)`` k-space.
# - The result is coil k-space, combined as for GRAPPA.
#
# POCSENSE and SENSE
# ------------------
#
# Both need sensitivities, here from ESPIRiT on the same calibration lines.
# :func:`bartorch.apps.pocsense` returns coil k-space;
# :func:`bartorch.apps.pics` returns the image.
maps = bt.ecalib(measured[:, None], maps=1, calib_size=CALIBRATION)[:, 0]
pocs = apps.pocsense(measured[:, None], maps, maxiter=50)[:, 0]
pocs_image = bartorch.rss(bartorch.ifft(pocs, axes=(-2, -1)), axes=(0,))
sense_image = apps.pics(measured[:, None], maps, l2=0.001, maxiter=30).abs()

# %%
# SENSE in closed form
# --------------------
#
# On a pattern that repeats with a period, here every third line without the
# calibration lines, Tikhonov-regularized SENSE separates into one small
# system per aliasing set: the voxels a third of the field of view apart.
# :class:`bartorch.apps.SenseUnfolding` forms the inverses of those systems
# once, from the sensitivities and the pattern, and each application is one
# adjoint and a batched matrix product: the converged solution of the
# conjugate-gradient solve, without iterations.
unfold = apps.SenseUnfolding(maps, lattice[:, None].expand(SIZE, SIZE), 0.001)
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
axes[0, 0].imshow(reference.abs(), cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("fully sampled")
for axis, (name, image) in zip(axes[0, 1:], results.items()):
    image = image.abs()
    image = image * float((image * reference.abs()).sum() / (image * image).sum())
    axis.imshow(image, cmap="gray", vmin=0, vmax=peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# All five unfold the threefold aliasing. GRAPPA and SPIRiT work without
# sensitivities, and their images keep the root-sum-of-squares shading of the
# coils; the SENSE variants and POCSENSE use the ESPIRiT maps. The closed-form
# SENSE has no calibration lines, so it uses fewer samples than the others. The NRMSE values printed
# above compare each with the fully sampled image after a least-squares
# scaling.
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
