r"""
=======================================
Phase unwrapping
=======================================

Compare Laplacian phase unwrapping [#schofield]_ with ROMEO [#romeo]_
on a simulated field distribution. With echo time :math:`\mathrm{TE}`,
the off-resonance phase under the adopted convention is
:math:`\phi=2\pi f\mathrm{TE}`, where :math:`f` is the frequency in
Hz and TE is in seconds. The measured phase is known modulo
:math:`2\pi`, so spatial or additional temporal information is needed
to estimate the unwrapped phase.

**Learning objectives**

- Create wrapped phase from a known off-resonance field.
- Compare Laplacian and ROMEO unwrapping against the simulated phase.

**Prerequisites:** lesson 1, :doc:`../01-basics/01-tensors-and-commands`.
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
# Simulated phase
# ---------------
#
# A Gaussian frequency offset of 150 Hz at its maximum and an echo
# time of 20 ms yield three complete phase cycles at the peak.
# Use the phantom support as a mask for ROMEO and as weights for
# Laplacian unwrapping, and measure the fraction of voxels whose
# unwrapped error exceeds half a turn after removing a common
# integer multiple of :math:`2\pi`.
import math

import torch

import bartorch.tools as bt


SIZE = 128
LONG_ECHO = 20e-3  # s

y, x = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
support = bt.phantom(SIZE).abs() > 0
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
figure, axes = panels(4)
shown = {
    "true phase": (truth * support, "viridis"),
    "wrapped phase": (wrapped * support, "twilight"),
    "Laplacian": (laplacian * support, "viridis"),
    "ROMEO": (romeo * support, "viridis"),
}
limits = {
    "viridis": (float(truth[support].min()), float(truth[support].max())),
    "twilight": (-math.pi, math.pi),
}
for axis, (name, (image, colours)) in zip(axes[0], shown.items()):
    low, high = limits.get(colours, (None, None))
    # Transpose BART-image panels for upright anatomical display only.
    axis.imshow(image.T, origin="upper", cmap=colours, vmin=low, vmax=high)
    axis.set_title(name)
plt.show()
# sphinx_gallery_end_ignore

# %%
# A spatial unwrapping cannot resolve the global integer-cycle
# ambiguity without a phase reference. The Laplacian approach estimates
# a smooth phase through FFT-based inversion, while ROMEO follows a
# minimum spanning tree based on local reliability. In measured data
# noise, signal voids, disconnected regions and large intervoxel
# phase differences can limit both methods.
#
# References
# ----------
#
# .. [#schofield] Schofield MA, Zhu Y. Fast phase unwrapping algorithm for
#    interferometric applications. *Opt Lett* 28(14):1194-1196 (2003).
# .. [#romeo] Dymerska B, Eckstein K, Bachrata B, et al. Phase unwrapping with
#    a rapid opensource minimum spanning tree algorithm (ROMEO). *Magn Reson
#    Med* 85(4):2294-2308 (2021).
