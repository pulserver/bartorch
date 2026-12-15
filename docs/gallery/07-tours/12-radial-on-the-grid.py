"""
=========================================
Radial samples on the Cartesian grid
=========================================

In this tour you move radial samples onto the Cartesian grid with iGROG and
reconstruct them with a Cartesian SENSE operator, then compare with the
NUFFT-based SENSE reconstruction of lesson 8.

GRAPPA operator gridding (GROG) [#seiberlich]_ shifts each non-Cartesian
sample to its nearest grid point with a GRAPPA kernel over the neighbouring
samples of its readout and all coils. iGROG [#igrog]_ computes that kernel in
closed form from the coil correlations of a Cartesian calibration region, so
there is no fit per shift. Once the samples are on the grid, the encoding is
Cartesian: its normal operator is FFTs on the image grid, with no
oversampled grid and no NUFFT.

Prerequisites: lessons 2 and 8, :doc:`../01-basics/02-from-kspace-to-image`
and :doc:`../04-non-cartesian/02-radial-sense`.

**Learning objectives**

- Grid radial samples with :func:`bartorch.tools.igrog` from a Cartesian
  calibration region.
- Encode the gridded samples with :func:`bartorch.linop.CartesianSense` and
  ``positions=``, with the noise weights iGROG returns.
- Compare the result with :class:`bartorch.linop.NoncartesianSense` on the
  same samples.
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
# An analytical phantom under eight simulated coils, sampled on 96 golden-angle
# spokes, and a 24 x 24 Cartesian calibration region of the same object, as a
# separate low-resolution scan provides it.
import time

import torch

import bartorch
import bartorch.tools as bt

from bartorch import linop, optim

SIZE = 128
COILS = 8
SPOKES = 96
CALIBRATION = 24

image = bt.phantom(SIZE).to(torch.complex64)
sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

trajectory = bt.traj(readout=SIZE, spokes=SPOKES, radial=True, golden=True)
E = linop.NoncartesianSense(sensitivities, (SIZE, SIZE), traj=trajectory)
measured = bt.noise(E(image), variance=1e-4, seed=7)  # (coils, spokes, readout)

centre = slice(SIZE // 2 - CALIBRATION // 2, SIZE // 2 + CALIBRATION // 2)
cartesian = bartorch.fft(sensitivities * image, axes=(-1, -2), unitary=True)
calibration = cartesian[:, centre, centre]

# %%
# Gridding
# --------
#
# :func:`bartorch.tools.igrog` takes the samples ``(coils, *shots, samples)``,
# the trajectory ``(*shots, samples, 2)`` in grid units and the calibration
# ``(coils, y, x)``. It returns the moved samples ``values`` ``(coils, M)``,
# the flat grid index each landed on, and ``weights()``, which whiten the
# noise the kernels change from sample to sample.
coordinates = trajectory.real[..., :2].contiguous()
gridded = bt.igrog(measured, coordinates, (SIZE, SIZE), calibration)
positions = torch.stack([gridded.index // SIZE, gridded.index % SIZE], -1)  # (M, (y, x))
weights = gridded.weights()
print(f"{measured.shape[1] * measured.shape[2]} samples, {gridded.index.numel()} on the grid")

# %%
# - A sample past the grid's extent, at the corners of the spokes, is not
#   moved; ``index`` counts only those that were.
# - Several samples near the centre land on the same grid point; each is kept
#   as a sample of its own.
#
# Reconstruction
# --------------
#
# With ``positions`` of two indices, each position is one sample on the grid
# and the samples are ``(coils, M)``. ``weights`` multiply the samples, so
# the data is weighted the same way.
A = linop.CartesianSense(sensitivities, (SIZE, SIZE), positions=positions, weights=weights)

start = time.perf_counter()
on_grid = optim.cg(gridded.values * weights, A, maxiter=30)
grid_time = time.perf_counter() - start

start = time.perf_counter()
on_trajectory = optim.cg(measured, E, maxiter=30)
nufft_time = time.perf_counter() - start

print(f"iGROG + CartesianSense: {grid_time:.2f} s")
print(f"NoncartesianSense:      {nufft_time:.2f} s")
for name, result in {"iGROG": on_grid, "NUFFT": on_trajectory}.items():
    print(f"{name:>5}: NRMSE {bt.nrmse(image.abs(), result.abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3)
peak = float(image.abs().max())
for axis, (name, shown) in zip(
    axes[0], {"phantom": image, "iGROG": on_grid, "NUFFT": on_trajectory}.items()
):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axis.imshow(shown, cmap="gray", vmin=0, vmax=peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The two reconstructions agree to within the gridding error, which is small
# where the calibration region describes the coils well. The gridded encoding
# is applied by FFTs on the image grid: its cost does not depend on the
# number of samples once its normal kernel is built, which matters for long
# readouts and many spokes.
#
# References
# ----------
#
# .. [#seiberlich] Seiberlich N, Breuer FA, Blaimer M, Barkauskas K, Jakob PM,
#    Griswold MA. Non-Cartesian data reconstruction using GRAPPA operator
#    gridding (GROG). *Magn Reson Med* 58(6):1257-1265 (2007).
# .. [#igrog] Abraham D, Blumenthal M, Uecker M, Ong F, et al. Implicit GROG
#    for non-Cartesian MRI (iGROG). arXiv:2310.10823.
