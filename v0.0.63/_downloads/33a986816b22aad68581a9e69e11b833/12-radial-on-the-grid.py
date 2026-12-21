r"""
=========================================
Radial samples on the Cartesian grid
=========================================

Compare radial SENSE reconstruction using a NUFFT with a Cartesian
SENSE reconstruction after implicit GRAPPA operator gridding (iGROG).
GROG [#seiberlich]_ uses multicoil correlations to shift nonuniform
samples onto the Cartesian grid. The iGROG variant [#igrog]_ computes
interpolation coefficients from the source sample displacements and
a Cartesian calibration region. After gridding, Cartesian operators
can evaluate the normal operator directly on the image grid.

**Learning objectives**

- Calibrate iGROG interpolation from Cartesian k-space.
- Compare gridded Cartesian SENSE with non-Cartesian SENSE using the
  original trajectory.

**Prerequisites:** lessons 2 and 8, :doc:`../01-basics/02-from-kspace-to-image`
and :doc:`../04-non-cartesian/02-radial-sense`.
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
# Simulate 96 golden-angle radial spokes of a phantom observed by eight
# coils. Generate a separate Cartesian calibration region (24 x 24) of
# the same object and coil sensitivities.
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
# iGROG
# -----
#
# :class:`bartorch.tools.iGROG` takes radial samples of shape
# ``(coils, *shots, samples)``, trajectory coordinates in grid units
# in ``(kx, ky)`` order, and Cartesian calibration data of shape
# ``(coils, y, x)``. Its result contains individual shifted samples
# and their flat Cartesian grid indices. Convert the latter to row-column
# indices for the Cartesian encoding. The returned weights compensate
# estimated changes in noise variance between interpolated samples;
# they are not a full covariance whitening across coils and samples.
coordinates = trajectory.real[..., :2].contiguous()
gridded = bt.iGROG(calibration)(measured, coordinates, (SIZE, SIZE))
positions = torch.stack([gridded.index // SIZE, gridded.index % SIZE], -1)  # (M, (y, x))
weights = gridded.weights()
print(f"{measured.shape[1] * measured.shape[2]} samples, {gridded.index.numel()} on the grid")

# %%
# Cartesian reconstruction
# ------------------------
#
# Samples whose nearest grid point is outside the grid are excluded; multiple
# samples shifted to the same point remain distinct observations. Encode
# the shifted data with :func:`bartorch.linop.CartesianSense` using
# ``positions=`` and apply the same weights to the measured values.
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
    # Transpose BART-image panels for upright anatomical display only.
    axis.imshow(shown.T, origin="upper", cmap="gray", vmin=0, vmax=peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare reconstruction time and scaled magnitude NRMSE for both
# methods. These timings cover the iterative solves, not iGROG calibration
# and interpolation. The Cartesian normal operator avoids the
# oversampled NUFFT grid; its application after precomputation is
# independent of the number of gridded observations. The interpolation
# changes the data model, so exact agreement with a NUFFT reconstruction
# is not guaranteed.
#
# References
# ----------
#
# .. [#seiberlich] Seiberlich N, Breuer FA, Blaimer M, Barkauskas K, Jakob PM,
#    Griswold MA. Non-Cartesian data reconstruction using GRAPPA operator
#    gridding (GROG). *Magn Reson Med* 58(6):1257-1265 (2007).
# .. [#igrog] Abraham D, Blumenthal M, Uecker M, Ong F, et al. Implicit GROG
#    for non-Cartesian MRI (iGROG). arXiv:2310.10823.
