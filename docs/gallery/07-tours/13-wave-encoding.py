"""
=========================================
Wave encoding
=========================================

In this tour you reconstruct an accelerated scan whose readout carries a
sinusoidal phase-encoding gradient, as Wave-CAIPI [#bilgic]_ plays it, and
compare it with the same lines read out without the wave.

The wave gradient moves each readout sample along the phase-encoding axis by
a different amount, so a voxel's signal is spread along the readout in
proportion to its position along y. Voxels that alias onto each other in a
SENSE reconstruction are then spread differently, and the coil sensitivities
separate them with less noise amplification. The encoding is the Cartesian
one with a point spread function applied in the hybrid space between the
readout transform and the phase-encoding transform.

Prerequisites: lessons 2 and 5, :doc:`../01-basics/02-from-kspace-to-image`
and :doc:`../03-regularization/01-operators-and-solvers`.

**Learning objectives**

- Build a wave-encoded SENSE operator with :class:`bartorch.linop.WaveSense`
  from the gradient limits and the readout.
- Reconstruct it with :func:`bartorch.optim.cg`, as for Cartesian SENSE.
- Compare the noise of the two at the same acceleration.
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
# Two encodings of the same lines
# -------------------------------
#
# An analytical phantom under eight simulated coils, every fourth
# phase-encoding line. The wave is the largest sine of three cycles over a
# 4 ms readout that a 2 G/cm, 180 T/m/s gradient allows, on 1.5 mm voxels.
# Its readout is sampled three times over the image width, since the wave
# spreads each voxel along it.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import linop, optim

SIZE = 128
COILS = 8
ACCELERATION = 4
READOUT = 3 * SIZE

image = bt.phantom(SIZE).to(torch.complex64)
sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

lines = torch.zeros(SIZE, 1, dtype=torch.complex64)
lines[::ACCELERATION] = 1

cartesian = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=lines)
wave = linop.WaveSense(
    sensitivities,
    (SIZE, SIZE),
    readout=READOUT,
    pattern=lines,
    centred=True,
    max_grad=2.0,  # G/cm
    max_slew=18000.0,  # G/cm/s
    cycles=3,
    adc=4.0,  # ms
    resolution=0.15,  # cm
)
print(f"Cartesian {cartesian.ishape} -> {cartesian.oshape}")
print(f"wave      {wave.ishape} -> {wave.oshape}")

# %%
# - The wave samples are ``(coils, y, readout)``: the readout is longer than
#   the image's ``x``.
# - Both operators are centred and unitary, so the same noise variance on
#   their samples is the same noise per sample.
#
# Reconstruction
# --------------
#
# The two are solved the same way, with a small Tikhonov weight.
results = {}
for name, A in {"Cartesian": cartesian, "wave": wave}.items():
    measured = bt.noise(A(image), variance=1e-4, seed=3)
    results[name] = optim.cg(measured, A, lambda_=1e-3, maxiter=60)
    print(f"{name:>9}: NRMSE {bt.nrmse(image.abs(), results[name].abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3)
peak = float(image.abs().max())
axes[0, 0].imshow(image.abs(), cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("phantom")
for axis, (name, shown) in zip(axes[0, 1:], results.items()):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axis.imshow(shown, cmap="gray", vmin=0, vmax=peak)
    axis.set_title(f"R = {ACCELERATION}, {name}")
plt.show()
# sphinx_gallery_end_ignore

# %%
# At fourfold acceleration along one axis the Cartesian reconstruction
# amplifies the noise where the coils cannot tell the aliased voxels apart;
# the wave spreads those voxels along the readout and the coils separate them
# better. In 3D, a second wave along z with a CAIPI shift between partitions
# does the same across both phase-encoding axes.
#
# References
# ----------
#
# .. [#bilgic] Bilgic B, Gagoski BA, Cauley SF, et al. Wave-CAIPI for highly
#    accelerated 3D imaging. *Magn Reson Med* 73(6):2152-2162 (2015).
