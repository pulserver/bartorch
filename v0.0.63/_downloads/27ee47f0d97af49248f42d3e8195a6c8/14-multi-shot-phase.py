r"""
=========================================
Multi-shot phase correction
=========================================

Estimate relative shot phases and reconstruct a common image from a
two-shot segmented Cartesian acquisition, as in MUSE [#muse]_.
Shot-dependent phase variations, such as those caused by motion during
diffusion encoding, produce inconsistent k-space and ghosting even when
the combined pattern samples the entire grid.

**Learning objectives**

- Simulate Cartesian shots with different image phases.
- Estimate shot phases and reconstruct the common image with a joint
  encoding.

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
# Two-shot acquisition
# --------------------
#
# Simulate eight-coil Cartesian data with two interleaved phase-encoding
# patterns. Each shot has a different second-order polynomial phase over
# the FOV.
import torch

import bartorch
import bartorch.tools as bt

from bartorch import linop, optim

SIZE = 128
COILS = 8
SHOTS = 2
ORDER = 2

image = bt.phantom(SIZE).to(torch.complex64)
sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

masks = torch.zeros(SHOTS, 1, SIZE, dtype=torch.bool)  # (shots, z, y)
for shot in range(SHOTS):
    masks[shot, :, shot::SHOTS] = True

phase_model = bt.ShotPhaseModel(sensitivities[:, None], masks, order=ORDER)
basis = phase_model.basis
generator = torch.Generator().manual_seed(4)
coefficients = 0.4 * torch.randn(SHOTS, basis.shape[0], generator=generator)
true_phases = torch.einsum("st,tzyx->szyx", coefficients, basis)

encoding = linop.CartesianSense(sensitivities, (SIZE, SIZE))
acquired = phase_model.encoding(true_phases, encoding)
kspace = bt.noise(acquired(image), variance=1e-4, seed=5)  # (coils, y, x)

# %%
# Ignoring relative phase
# -----------------------
#
# The shot-specific sampling masks have shape ``(shots, z, y)``
# with one partition here. :meth:`bartorch.tools.ShotPhaseModel.encoding` models
# the combined data from the image multiplied by each shot's phase and
# sampled by the corresponding mask. First reconstruct with a single
# SENSE operator that omits these phases.
ignored = optim.cg(kspace, encoding, lambda_=1e-3, maxiter=30)

# %%
# Alternating phase and image estimation
# --------------------------------------
#
# Initialize the image with a SENSE reconstruction of the first shot.
# Estimate the shot phases over the polynomial basis with
# :meth:`bartorch.tools.ShotPhaseModel.estimate`, then solve for the
# common image using the phase-modulated encoding of every shot. Repeat
# three times, using the first shot as the phase reference.
first = masks[0, 0].to(torch.complex64)[:, None]  # (y, 1)
single = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=first)
corrected = optim.cg(kspace * first, single, lambda_=1e-3, maxiter=30)
phases = torch.zeros(SHOTS, 1, SIZE, SIZE)
for _ in range(3):
    phases = phase_model.estimate(kspace[:, None], corrected[None], phases)
    model = phase_model.encoding(phases, encoding)
    corrected = optim.cg(kspace, model, lambda_=1e-3, maxiter=30)

for name, result in {"phases ignored": ignored, "phases fitted": corrected}.items():
    print(f"{name:>14}: NRMSE {bt.nrmse(image.abs(), result.abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3)
peak = float(image.abs().max())
# Transpose BART-image panels for upright anatomical display only.
axes[0, 0].imshow(image.abs().T, origin="upper", cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("phantom")
for axis, (name, shown) in zip(
    axes[0, 1:], {"phases ignored": ignored, "phases fitted": corrected}.items()
):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axis.imshow(shown.T, origin="upper", cmap="gray", vmin=0, vmax=0.5 * peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Inspect the half-FOV ghosting in the images and compare the magnitude
# NRMSE. The corrected image retains a common phase that cannot be
# separated from the shot phases without an independent reference. The
# quality of the estimate depends on single-shot parallel-imaging
# conditioning, the chosen phase basis, and the validity of the shared
# magnitude assumption.
#
# References
# ----------
#
# .. [#muse] Chen NK, Guidon A, Chang HC, Song AW. A robust multi-shot scan
#    strategy for high-resolution diffusion weighted MRI enabled by
#    multiplexed sensitivity-encoding (MUSE). *NeuroImage* 72:41-47 (2013).
