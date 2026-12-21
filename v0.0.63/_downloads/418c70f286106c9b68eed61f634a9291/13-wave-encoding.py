r"""
=========================================
Wave encoding
=========================================

Compare Cartesian SENSE with its wave-encoded counterpart for
fourfold undersampling. Oscillating phase-encoding gradients introduce
a position-dependent point spread function along the readout, helping
the encoding distinguish otherwise aliased voxels. Wave-CAIPI combines
this principle with three-dimensional controlled aliasing [#bilgic]_.

**Learning objectives**

- Construct a wave-encoded forward model and simulate accelerated Cartesian
  measurements.
- Compare conventional and wave-encoded SENSE reconstruction under the same
  undersampling.

**Prerequisites:** lessons 2 and 5, :doc:`../01-basics/02-from-kspace-to-image`
and :doc:`../03-regularization/01-operators-and-solvers`.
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
# Wave-encoded and Cartesian acquisitions
# ---------------------------------------
#
# Use the same eight simulated coils and every fourth phase-encoding line.
# The synthetic wave model uses three oscillations over a 4 ms readout,
# voxel size 1.5 mm, a gradient amplitude bound of 2 G/cm and a slew-rate
# bound of 180 T/m/s. Extend the wave readout matrix threefold to
# accommodate the spatial spread of the signal. This constructs an
# encoding model rather than a complete scanner gradient sequence.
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
# Reconstruction
# --------------
#
# The wave data have shape ``(coils, y, readout)``, with readout
# extent larger than the image matrix. Use the same complex noise variance
# per acquired sample and CG-SENSE with a small Tikhonov penalty. The
# sample counts differ, so this is not a scanner comparison matched for
# ADC bandwidth or acquisition time.
results = {}
for name, A in {"Cartesian": cartesian, "wave": wave}.items():
    measured = bt.noise(A(image), variance=1e-4, seed=3) * lines
    results[name] = optim.cg(measured, A, lambda_=1e-3, maxiter=60)
    print(f"{name:>9}: NRMSE {bt.nrmse(image.abs(), results[name].abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3)
peak = float(image.abs().max())
# Transpose BART-image panels for upright anatomical display only.
axes[0, 0].imshow(image.abs().T, origin="upper", cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("phantom")
for axis, (name, shown) in zip(axes[0, 1:], results.items()):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axis.imshow(shown.T, origin="upper", cmap="gray", vmin=0, vmax=peak)
    axis.set_title(f"R = {ACCELERATION}, {name}")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The wave encoding alters the conditioning of the accelerated
# problem. Compare the scaled NRMSE and images for these particular coils
# and gradient settings; a single noise realization does not establish
# a general g-factor or SNR improvement. Three-dimensional Wave-CAIPI
# uses oscillations along both phase-encoding axes and a controlled
# aliasing pattern between partitions.
#
# References
# ----------
#
# .. [#bilgic] Bilgic B, Gagoski BA, Cauley SF, et al. Wave-CAIPI for highly
#    accelerated 3D imaging. *Magn Reson Med* 73(6):2152-2162 (2015).
