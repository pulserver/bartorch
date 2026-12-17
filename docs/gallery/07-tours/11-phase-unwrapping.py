"""
=======================================
Phase unwrapping
=======================================

In this tour you unwrap a phase that has passed through several turns, as a
gradient-echo image at a long echo time shows it near an air cavity.

The phase of a gradient-echo image at echo time :math:`\\mathrm{TE}` grows as
:math:`\\phi = 2\\pi f\\,\\mathrm{TE}` with the off-resonance frequency
:math:`f`. Only :math:`\\phi` modulo :math:`2\\pi` is measured, so beyond
:math:`|f| = 1 / (2\\,\\mathrm{TE})` the phase wraps and has to be
unwrapped spatially before it can be read as a field. The Laplacian method
[#schofield]_ inverts the Laplacian of the phase by FFT in one step; ROMEO
[#romeo]_ grows the unwrapped region along the most reliable edges first.

Prerequisites: lesson 1, :doc:`../01-basics/01-tensors-and-commands`.

**Learning objectives**

- Unwrap a phase with :func:`bartorch.correct.laplacian_unwrap` and
  :func:`bartorch.correct.romeo_unwrap`.
- Count the voxels each leaves a whole turn off.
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
# A phase of several turns
# ------------------------
#
# A field bump of 150 Hz at an echo time of 20 ms gives three turns across
# the object. The simulated phase is defined everywhere; in a measurement the
# background holds noise, which ``weight`` and the mask keep out of the
# result.
import math

import torch

import bartorch.tools as bt
from bartorch import correct

SIZE = 128
LONG_ECHO = 20e-3  # s

y, x = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
support = bt.phantom(SIZE).abs() > 0
strong = 150.0 * torch.exp(-((x - 0.1) ** 2 + (y + 0.3) ** 2) / 0.18)  # Hz
truth = 2 * math.pi * strong * LONG_ECHO
magnitude = bt.phantom(SIZE).abs()
wrapped = torch.angle(torch.exp(1j * truth))

laplacian = correct.laplacian_unwrap(wrapped, weight=support.float())
romeo = correct.romeo_unwrap(wrapped[None], magnitude[None], support[None])[0]


def turns_off(unwrapped):
    """Voxels of the object whose whole turns differ from the truth, offset removed."""
    difference = (unwrapped - truth)[support]
    difference = difference - 2 * math.pi * torch.round(difference.median() / (2 * math.pi))
    return float((difference.abs() > math.pi).float().mean())


for name, unwrapped in {"Laplacian": laplacian, "ROMEO": romeo}.items():
    print(f"{name:>9}: {100 * turns_off(unwrapped):.1f} % of the object off by a turn")

# sphinx_gallery_start_ignore
figure, axes = panels(4)
shown = {
    "true phase": (truth * support, "viridis"),
    "wrapped phase": (wrapped * support, "twilight"),
    "Laplacian": (laplacian * support, "viridis"),
    "ROMEO": (romeo * support, "viridis"),
}
limits = {"RdBu_r": (-50, 50)}
for axis, (name, (image, colours)) in zip(axes[0], shown.items()):
    low, high = limits.get(colours, (None, None))
    axis.imshow(image, cmap=colours, vmin=low, vmax=high)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Both unwrappings recover the smooth phase up to a constant number of turns,
# which no spatial method can determine. The Laplacian method is one FFT
# solve and smooths a phase that changes by more than about a radian per
# voxel; ROMEO follows steeper phase and uses the magnitude to route around
# low-signal voxels, at the cost of a graph traversal.
#
# References
# ----------
#
# .. [#schofield] Schofield MA, Zhu Y. Fast phase unwrapping algorithm for
#    interferometric applications. *Opt Lett* 28(14):1194-1196 (2003).
# .. [#romeo] Dymerska B, Eckstein K, Bachrata B, et al. Phase unwrapping with
#    a rapid opensource minimum spanning tree algorithm (ROMEO). *Magn Reson
#    Med* 85(4):2294-2308 (2021).
