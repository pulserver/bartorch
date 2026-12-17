"""
=========================================
Multi-shot phase correction
=========================================

In this tour you reconstruct a segmented acquisition whose shots each add
their own smooth phase to the image, as motion during diffusion encoding
leaves it, by estimating the phases and the image in turn as MUSE
[#muse]_ does.

Each shot reads every second phase-encoding line. Together the shots sample
k-space fully, but a phase that differs from shot to shot makes the lines
inconsistent, and a reconstruction that ignores it shows ghosts half the field
of view apart. With the phases known, the encoding of shot
:math:`s` is the SENSE encoding of the image times :math:`e^{i\\phi_s}` on
its lines, and the image is again the solution of one linear problem.

Prerequisites: lessons 2 and 5, :doc:`../01-basics/02-from-kspace-to-image`
and :doc:`../03-regularization/01-operators-and-solvers`.

**Learning objectives**

- Build the encoding of a segmented acquisition with per-shot phases with
  :func:`bartorch.correct.shot_encoding`.
- Fit smooth shot phases over :func:`bartorch.correct.shot_phase_basis` with
  :func:`bartorch.correct.estimate_shot_phases`.
- Start from one shot's SENSE image and alternate the two to remove the
  shot-to-shot ghosts.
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
# A two-shot acquisition
# ----------------------
#
# An analytical phantom under eight simulated coils, read in two
# interleaved shots. Each shot's phase is a random second-order polynomial
# over the field of view, up to about a radian.
import torch

import bartorch
import bartorch.tools as bt
from bartorch import correct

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

basis = correct.shot_phase_basis((1, SIZE, SIZE), ORDER)  # (terms, z, y, x)
generator = torch.Generator().manual_seed(4)
coefficients = 0.4 * torch.randn(SHOTS, basis.shape[0], generator=generator)
true_phases = torch.einsum("st,tzyx->szyx", coefficients, basis)

encoding = linop.CartesianSense(sensitivities, (SIZE, SIZE))
acquired = correct.shot_encoding(encoding, masks, torch.exp(1j * true_phases))
kspace = bt.noise(acquired(image), variance=1e-4, seed=5)  # (coils, y, x)

# %%
# - ``masks`` holds the lines of each shot, ``(shots, z, y)``, here one
#   partition.
# - ``shot_encoding`` sums the shots: its output is the coil k-space of the
#   whole acquisition.
#
# Ignoring the phases
# -------------------
#
# Solved as one fully sampled image, the shots disagree:
ignored = optim.cg(kspace, encoding, lambda_=1e-3, maxiter=30)

# %%
# Phases and image in turn
# ------------------------
#
# The first shot alone is a twofold undersampled scan with a single phase,
# so SENSE reconstructs it without ghosts; its phase is the first shot's.
# From that image, :func:`bartorch.correct.estimate_shot_phases` fits each
# shot's phase over the polynomial basis, relative to the first shot, and the
# image is solved again from every shot under
# :func:`bartorch.correct.shot_encoding` with those phases. Three rounds:
first = masks[0, 0].to(torch.complex64)[:, None]  # (y, 1)
single = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=first)
corrected = optim.cg(kspace * first, single, lambda_=1e-3, maxiter=30)
phases = torch.zeros(SHOTS, 1, SIZE, SIZE)
for _ in range(3):
    phases = correct.estimate_shot_phases(
        kspace[:, None], sensitivities[:, None], masks, corrected[None], phases, basis
    )
    model = correct.shot_encoding(encoding, masks, torch.exp(1j * phases))
    corrected = optim.cg(kspace, model, lambda_=1e-3, maxiter=30)

for name, result in {"phases ignored": ignored, "phases fitted": corrected}.items():
    print(f"{name:>14}: NRMSE {bt.nrmse(image.abs(), result.abs(), scaled=True):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(3)
peak = float(image.abs().max())
axes[0, 0].imshow(image.abs(), cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("phantom")
for axis, (name, shown) in zip(
    axes[0, 1:], {"phases ignored": ignored, "phases fitted": corrected}.items()
):
    shown = shown.abs()
    shown = shown * float((shown * image.abs()).sum() / (shown * shown).sum())
    axis.imshow(shown, cmap="gray", vmin=0, vmax=0.5 * peak)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The images are shown at half the phantom's peak to bring out the ghosts.
# Ignoring the phases leaves ghosts half the field of view away. With the
# phases fitted, compare how much of them remains; the image keeps the first
# shot's phase, which no fit can separate from the object's.
#
# References
# ----------
#
# .. [#muse] Chen NK, Guidon A, Chang HC, Song AW. A robust multi-shot scan
#    strategy for high-resolution diffusion weighted MRI enabled by
#    multiplexed sensitivity-encoding (MUSE). *NeuroImage* 72:41-47 (2013).
