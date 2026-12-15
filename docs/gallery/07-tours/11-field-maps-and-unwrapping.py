"""
=======================================
Field maps and phase unwrapping
=======================================

In this tour you estimate an off-resonance field map from the phase of a
gradient-echo image, and unwrap a phase that has passed through several turns.

The phase of a gradient-echo image at echo time :math:`\\mathrm{TE}` grows as
:math:`\\phi = 2\\pi f\\,\\mathrm{TE}` with the off-resonance frequency
:math:`f`. Only :math:`\\phi` modulo :math:`2\\pi` is measured. Where
:math:`|f| < 1 / (2\\,\\mathrm{TE})` the measured phase is the field itself,
up to the phase the coils add; beyond it the phase wraps and has to be
unwrapped spatially. The Laplacian method [#schofield]_ inverts the Laplacian
of the phase by FFT in one step; ROMEO [#romeo]_ grows the unwrapped region
along the most reliable edges first.

Prerequisites: lesson 1, :doc:`../01-basics/01-tensors-and-commands`.

**Learning objectives**

- Estimate a field map in Hz from single-echo coil images with
  :func:`bartorch.tools.field_map_from_phase`.
- Unwrap a phase with :func:`bartorch.tools.laplacian_unwrap` and
  :func:`bartorch.tools.romeo_unwrap`.
- Read where each unwrapping fails: steep phase and low signal.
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
# A field and its coil images
# ---------------------------
#
# Eight coil images of an analytical phantom, with a smooth off-resonance
# field: a bump of 40 Hz, as an air cavity leaves above it, on a linear
# gradient. At an echo time of 5 ms the phase stays within half a turn.
import math

import torch

import bartorch.tools as bt

SIZE = 128
COILS = 8
ECHO_TIME = 5e-3  # s

y, x = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
field = 40.0 * torch.exp(-((x - 0.1) ** 2 + (y + 0.3) ** 2) / 0.02) + 15.0 * x  # Hz
coil_images = bt.phantom(SIZE, coils=COILS)  # (coils, 1, y, x)
coil_images = coil_images * torch.exp(2j * math.pi * field * ECHO_TIME)
support = bt.phantom(SIZE).abs() > 0

# %%
# Field map from one echo
# -----------------------
#
# :func:`bartorch.tools.field_map_from_phase` combines the coil images with
# sensitivities low-pass filtered out of the images themselves, which removes
# the coil phase, and converts the phase of the smoothed combination to Hz.
estimated = bt.field_map_from_phase(coil_images, echo_time=ECHO_TIME)[0]
print(f"{tuple(estimated.shape)} map in Hz")

# %%
# - ``echo_time`` is in seconds and the map is in Hz, ``(z, y, x)``.
# - The map is unambiguous only for :math:`|f| < 1 / (2\,\mathrm{TE})`,
#   100 Hz here.
# - A field that varies as slowly as the coil sensitivities cannot be told
#   apart from coil phase in one echo: it goes into the sensitivities, and the
#   map keeps the faster part, here the bump rather than the linear gradient.
#   The difference of two echoes removes the coil phase and keeps all of it.
#
# Unwrapping a phase of several turns
# -----------------------------------
#
# At a longer echo time, or a stronger field, the phase passes through
# several turns. Here a wider bump of 150 Hz at an echo time of 20 ms gives
# three turns across the object. The simulated phase is defined everywhere;
# in a measurement the background holds noise, which ``weight`` and the mask
# keep out of the result.
LONG_ECHO = 20e-3
strong = 150.0 * torch.exp(-((x - 0.1) ** 2 + (y + 0.3) ** 2) / 0.18)  # Hz
truth = 2 * math.pi * strong * LONG_ECHO
magnitude = bt.phantom(SIZE).abs()
wrapped = torch.angle(torch.exp(1j * truth))

laplacian = bt.laplacian_unwrap(wrapped, weight=support.float())
romeo = bt.romeo_unwrap(wrapped[None], magnitude[None], support[None])[0]


def turns_off(unwrapped):
    """Voxels of the object whose whole turns differ from the truth, offset removed."""
    difference = (unwrapped - truth)[support]
    difference = difference - 2 * math.pi * torch.round(difference.median() / (2 * math.pi))
    return float((difference.abs() > math.pi).float().mean())


for name, unwrapped in {"Laplacian": laplacian, "ROMEO": romeo}.items():
    print(f"{name:>9}: {100 * turns_off(unwrapped):.1f} % of the object off by a turn")

# sphinx_gallery_start_ignore
figure, axes = panels(5)
shown = {
    "true field (Hz)": (field * support, "RdBu_r"),
    "estimated (Hz)": (estimated * support, "RdBu_r"),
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
# The single-echo estimate shows the bump inside the object; outside it,
# where there is no signal, the map is not defined.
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
