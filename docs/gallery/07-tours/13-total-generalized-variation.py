"""
=========================================
Total generalized variation
=========================================

In this tour you compare total variation (TV) with second-order total
generalized variation (TGV) on an object with smooth intensity shading, as a
receive bias or a slow change of tissue leaves it.

TV penalizes the gradient, so it favours images that are piecewise constant:
a smooth ramp is reconstructed as a staircase. TGV [#bredies]_ splits the
gradient into a part :math:`z` that may vary smoothly and a remainder, and
penalizes the remainder and the derivative of :math:`z`:

.. math::

   \\mathrm{TGV}(x) = \\min_z \\; \\alpha_1 \\lVert \\nabla x - z \\rVert_1
       + \\alpha_0 \\lVert \\mathcal{E} z \\rVert_1,

with :math:`\\mathcal{E}` the symmetrized gradient. Piecewise linear images
cost nothing beyond their edges, so ramps stay ramps.

Prerequisites: lesson 6, :doc:`../03-regularization/02-regularized-reconstruction`.

**Learning objectives**

- Reconstruct with :class:`bartorch.priors.TotalGeneralizedVariation` in
  :func:`bartorch.apps.pics`.
- Recognize TV staircasing on smooth shading, and its absence with TGV.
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
# An analytical phantom under a linear intensity ramp, eight simulated coils,
# every third phase-encoding line plus 24 central lines, with noise.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import apps, priors

SIZE = 128
COILS = 8
ACCELERATION = 3
CALIBRATION = 24

y, x = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
image = (bt.phantom(SIZE).abs() * (1.0 + 0.6 * x)).to(torch.complex64)
sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

clean = bartorch.fft(sensitivities * image, axes=(-2, -1), unitary=True)
kspace = bt.noise(clean, variance=3e-4, seed=42)
lines = torch.zeros(SIZE, dtype=torch.bool)
lines[::ACCELERATION] = True
lines[SIZE // 2 - CALIBRATION // 2 : SIZE // 2 + CALIBRATION // 2] = True
measured = (kspace * lines[:, None])[:, None]  # (coils, 1, y, x)

maps = bt.ecalib(measured, maps=1, calib_size=CALIBRATION, crop=0.8)

# %%
# TV and TGV
# ----------
#
# Both terms take the image axes they differentiate and a weight, and both
# need a splitting method: ADMM here. TGV adds the vector field :math:`z` to
# the optimization variable, which ``pics`` counts for itself.
WEIGHT = 0.01
tv = apps.pics(
    measured,
    maps,
    regularizers=priors.TotalVariation((-1, -2), WEIGHT),
    solver="admm",
    maxiter=100,
)
tgv = apps.pics(
    measured,
    maps,
    regularizers=priors.TotalGeneralizedVariation((-1, -2), WEIGHT),
    solver="admm",
    maxiter=100,
)

for name, result in {"TV": tv, "TGV": tgv}.items():
    print(f"{name:>3}: NRMSE {bt.nrmse(image.abs(), result.abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3, rows=2)
peak = float(image.abs().max())
row = SIZE // 2 + 10
for column, (name, shown) in enumerate({"truth": image, "TV": tv, "TGV": tgv}.items()):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axes[0, column].imshow(shown, cmap="gray", vmin=0, vmax=peak)
    axes[0, column].axhline(row, color="C1", lw=0.8)
    axes[0, column].set_title(name)
    axes[1, column].set_axis_on()
    axes[1, column].plot(image.abs()[row], color="0.6", lw=1.0)
    axes[1, column].plot(shown[row], color="C1", lw=1.0)
    axes[1, column].set_xticks([])
    axes[1, column].set_yticks([])
plt.show()
# sphinx_gallery_end_ignore

# %%
# The bottom row plots the marked row against the truth in grey. TV
# reconstructs the ramp inside each region as flat steps; TGV follows it,
# while both keep the edges between regions sharp.
#
# References
# ----------
#
# .. [#bredies] Bredies K, Kunisch K, Pock T. Total generalized variation.
#    *SIAM J Imaging Sci* 3(3):492-526 (2010).
