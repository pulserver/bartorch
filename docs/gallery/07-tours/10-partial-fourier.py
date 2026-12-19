r"""
=====================================
Partial Fourier: homodyne and POCS
=====================================

Reconstruct partial-Fourier data using homodyne detection [#noll]_ and
projection onto convex sets (POCS) [#haacke]_. A real image has
conjugate-symmetric k-space; for a complex MR image, a low-resolution
phase estimate from the symmetric central lines provides an additional
constraint. This example compares both methods with zero filling and
with POCS using the known simulated phase.

**Learning objectives**

- Estimate the low-resolution phase from the acquired symmetric k-space
  region.
- Compare homodyne and POCS reconstruction with zero filling and a known
  phase reference.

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
# Acquisition
# -----------
#
# Use an analytical phantom with a known smooth quadratic phase.
# Retain 5/8 of the phase-encoding lines (axis ``-2``), including
# a symmetric region about the zero frequency; discard the remainder.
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

partial = apps.PartialFourier(sampled)
print("acquired lines along y:", partial.ranges[-2])
print("acquired lines along x:", partial.ranges[-1])

# %%
# Homodyne
# --------
#
# :class:`bartorch.apps.PartialFourier` detects the truncation
# of each axis and returns its inclusive acquired range.
# :func:`bartorch.apps.partial_fourier`, with the default
# ``method="homodyne"``, weights the acquired k-space and removes
# the low-resolution phase before taking the real component.
homodyne = partial.complete(zero_filled)

# %%
# POCS
# ----
#
# ``method="pocs"`` alternates the phase constraint and restoration
# of acquired k-space samples, for the specified number of sweeps.
# Its default phase is estimated from the symmetric central region by
# :meth:`bartorch.apps.PartialFourier.phase`. Supplying the true
# phase in this simulation helps isolate error due to phase estimation
# from noise and finite iteration count; it is not generally available
# from a low-resolution reference.
estimated = partial.phase(zero_filled)
pocs = partial.complete(zero_filled, method="pocs", maxiter=20)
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
# Transpose BART-image panels for upright anatomical display only.
axes[0, 0].imshow(truth.abs().T, origin="upper", cmap="gray", vmin=0, vmax=peak)
axes[0, 0].set_title("fully sampled")
axes[1, 0].imshow(torch.angle(estimated).T, origin="upper", cmap="twilight")
axes[1, 0].set_title("estimated phase")
for column, (name, image) in enumerate(results.items(), start=1):
    axes[0, column].imshow(image.abs().T, origin="upper", cmap="gray", vmin=0, vmax=peak)
    axes[0, column].set_title(name)
    axes[1, column].imshow(
        (image.abs() - truth.abs()).abs().T, origin="upper", cmap="gray", vmin=0, vmax=0.2 * peak
    )
    axes[1, column].set_title("difference")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare blurring along the phase-encoding axis and residual errors
# at edges. The estimated phase can be inaccurate where it varies on
# spatial scales not resolved by the symmetric central lines. The
# true-phase POCS comparison indicates the improvement possible from
# more accurate phase information in this simulation.
#
# References
# ----------
#
# .. [#noll] Noll DC, Nishimura DG, Macovski A. Homodyne detection in magnetic
#    resonance imaging. *IEEE Trans Med Imaging* 10(2):154-163 (1991).
# .. [#haacke] Haacke EM, Lindskog ED, Lin W. A fast, iterative,
#    partial-Fourier technique capable of local phase recovery. *J Magn Reson*
#    92(1):126-145 (1991).
