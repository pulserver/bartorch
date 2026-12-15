"""
=====================================
Partial Fourier: homodyne and POCS
=====================================

In this tour you complete an image from partial-Fourier k-space, where the
scan skips one end of the phase-encoding axis, by the two classical methods:
homodyne detection and projection onto convex sets (POCS).

The k-space of a real image is conjugate symmetric, so half of it determines
the rest. A measured image is not real: it carries a phase, mostly smooth.
Both methods estimate that phase from the central lines, which are sampled on
both sides of the centre. Homodyne [#noll]_ weights the acquired lines and
removes the phase, returning a real image. POCS [#haacke]_ alternates two
projections: onto images with the estimated phase, and onto images that keep
the measured k-space. It returns a complex image whose acquired lines are the
measured ones.

Prerequisites: lesson 1, :doc:`../01-basics/01-tensors-and-commands`.

**Learning objectives**

- Find the acquired range of a partial-Fourier axis with
  :func:`bartorch.apps.partial_fourier_range`.
- Complete the image by homodyne detection with
  :func:`bartorch.apps.partial_fourier`.
- Complete it by POCS, with the phase estimated by
  :func:`bartorch.apps.partial_fourier_phase` or given from a reference.
- Read the blurring and ringing each method leaves.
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
# An analytical phantom with a smooth phase, as off-resonance and coil phase
# leave it, sampled on 5/8 of the phase-encoding lines (axis ``-2``).
import torch

import bartorch
import bartorch.tools as bt

from bartorch import apps

SIZE = 128
FRACTION = 5 / 8

y, x = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
phase = torch.exp(1j * (1.2 * x + 0.8 * y**2))
truth = (bt.phantom(SIZE).abs() * phase).to(torch.complex64)

sampled = torch.zeros(SIZE, SIZE, dtype=torch.bool)
sampled[: round(FRACTION * SIZE)] = True
kspace = bartorch.fft(truth, (-1, -2), unitary=True) * sampled
kspace = bt.noise(kspace, variance=1e-6, seed=5) * sampled
zero_filled = bartorch.fft(kspace, (-1, -2), inverse=True, unitary=True)

print("acquired lines along y:", apps.partial_fourier_range(sampled, -2))
print("acquired lines along x:", apps.partial_fourier_range(sampled, -1))

# %%
# - ``partial_fourier_range`` returns the first and last acquired line of an
#   axis, or ``None`` when the axis is complete or only undersampled.
# - The zero-filled image is the input of both methods: the transform is
#   centred, with the zero frequency at index ``SIZE // 2``.
#
# Homodyne
# --------
#
# :func:`bartorch.apps.partial_fourier` with the default ``method="homodyne"``
# runs :func:`bartorch.tools.homodyne` along every partial-Fourier axis. The
# result is real: its phase was estimated from the symmetric central lines
# and removed.
homodyne = apps.partial_fourier(zero_filled, sampled)

# %%
# POCS
# ----
#
# ``method="pocs"`` takes the phase from
# :func:`bartorch.apps.partial_fourier_phase` (the image of the symmetric
# central lines) unless ``phase`` is given, and runs ``maxiter`` sweeps of
# :func:`bartorch.optim.pocs`. Given the true phase, as from a fully sampled
# low-resolution reference, POCS fills the missing lines exactly up to noise.
estimated = apps.partial_fourier_phase(zero_filled, sampled)
pocs = apps.partial_fourier(zero_filled, sampled, method="pocs", maxiter=20)
pocs_reference = apps.partial_fourier(
    zero_filled, sampled, method="pocs", phase=phase.to(torch.complex64), maxiter=20
)

results = {
    "zero-filled": zero_filled,
    "homodyne": homodyne,
    "POCS": pocs,
    "POCS, true phase": pocs_reference,
}
for name, image in results.items():
    print(f"{name:>17}: NRMSE {bt.nrmse(truth.abs(), image.abs()):.3f}")

# sphinx_gallery_start_ignore
figure, axes = panels(5, rows=2)
peak = float(truth.abs().max())
axes[0, 0].imshow(truth.abs(), cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("fully sampled")
axes[1, 0].imshow(torch.angle(estimated), cmap="twilight")
axes[1, 0].set_title("estimated phase")
for column, (name, image) in enumerate(results.items(), start=1):
    axes[0, column].imshow(image.abs(), cmap="gray", vmin=0, vmax=peak)
    axes[0, column].set_title(name)
    axes[1, column].imshow((image.abs() - truth.abs()).abs(), cmap="gray", vmin=0, vmax=0.2 * peak)
    axes[1, column].set_title("difference")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Zero filling blurs along ``y`` and rings at the edges, since the missing
# lines carry high frequencies. Homodyne and POCS restore the resolution;
# both leave a residue where the phase varies faster than the central lines
# can describe, and POCS with the true phase leaves only noise. The bottom
# row shows the magnitude of each difference to the fully sampled image.
#
# References
# ----------
#
# .. [#noll] Noll DC, Nishimura DG, Macovski A. Homodyne detection in magnetic
#    resonance imaging. *IEEE Trans Med Imaging* 10(2):154-163 (1991).
# .. [#haacke] Haacke EM, Lindskog ED, Lin W. A fast, iterative,
#    partial-Fourier technique capable of local phase recovery. *J Magn Reson*
#    92(1):126-145 (1991).
