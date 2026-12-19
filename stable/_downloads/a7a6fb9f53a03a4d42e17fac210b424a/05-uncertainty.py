r"""
======================
Uncertainty estimation
======================

Estimate the variability of an unrolled reconstruction under Monte
Carlo dropout [#gal]_ and random subsampling of its measured k-space.
Calibrate these two variability measures against known reference
images using an empirical conformal-style score quantile
[#angelopoulos]_ and evaluate coverage on separate slices.

The spread of randomized predictions is not the reconstruction error,
nor necessarily a calibrated posterior uncertainty. Split conformal
prediction can provide marginal coverage under exchangeability of the
calibration and test scores. Pooling correlated MRI voxels, including
slices from the same subject as in this illustrative simulation, does
not establish that assumption. The reported coverage is empirical on
these slices, not a population or voxel-specific guarantee.

**Learning objectives**

- Estimate reconstruction variability using Monte Carlo dropout and k-space
  subsampling.
- Calibrate empirical uncertainty bounds and evaluate coverage on held-out
  slices.

**Prerequisites:** lesson 11, :doc:`../06-learning/02-modl-with-admm`,
and :doc:`02-staged-training`.
"""

# %%

# sphinx_gallery_start_ignore
import csv
import logging
from pathlib import Path

import brainweb_dl
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from brainweb_dl import get_mri
from matplotlib.patches import Rectangle

PAGE_WIDTH = 7.8  # inches, the width of the documentation column


def panels(rows, columns, width=PAGE_WIDTH, bar=False):
    """A grid of square image panels, with room for one colorbar on the right if ``bar``."""
    side = (width - (0.9 if bar else 0.0)) / columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(width, rows * side + 0.45))
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_frame_on(False)
    return figure, axes


def show(axis, values, title=None, vmax=None, cmap="gray"):
    """One panel, of a magnitude."""
    values = values.detach().abs().cpu().numpy() if hasattr(values, "detach") else values
    handle = axis.imshow(values, cmap=cmap, vmin=0.0, vmax=vmax, origin="upper")
    if title is not None:
        axis.set_title(title)
    return handle


def nrmse(made, truth):
    return float((made.abs() - truth.abs()).norm() / truth.abs().norm())


def outline(axis, crop):
    rows, cols = crop
    axis.add_patch(
        Rectangle(
            (cols.start - 0.5, rows.start - 0.5),
            cols.stop - cols.start,
            rows.stop - rows.start,
            fill=False,
            edgecolor="#e8a33d",
            linewidth=1.5,
        )
    )


def compare(truth, results, crop, scale=None):
    """The reference and each result, whole and magnified on ``crop``, then the errors.

    With at most three images, the whole images and the magnified regions are
    the two rows of one figure; with more, each is a figure of its own. The
    last figure holds the magnitude error of each result relative to the peak
    of the reference, on one window ``scale`` shared by all of them (by
    default the 99th percentile of the largest error), and the NRMSE.
    """
    top = float(truth.abs().max())
    names = ["reference", *results]
    images = [truth, *results.values()]
    if len(images) <= 3:
        figure, axes = panels(2, len(images))
        whole, magnified = axes[0], axes[1]
    else:
        columns = (len(images) + 1) // 2
        whole = panels(2, columns)[1].ravel()
        magnified = panels(2, columns)[1].ravel()
    for axis, name, image in zip(whole, names, images):
        show(axis, image, name, vmax=top)
    outline(whole[0], crop)
    for axis, name, image in zip(magnified, names, images):
        show(axis, image[crop], f"{name}, enlarged" if len(images) > 3 else None, vmax=top)
    if len(images) <= 3:
        magnified[0].set_ylabel("enlarged")

    difference = [(made.abs() - truth.abs()).abs() / top for made in results.values()]
    if scale is None:
        scale = max(float(torch.quantile(d.flatten(), 0.99)) for d in difference)
    figure, axes = panels(1, len(results), bar=True)
    for axis, name, made, error in zip(axes[0], results, results.values(), difference):
        handle = show(
            axis, error, f"{name}\nNRMSE {nrmse(made, truth):.3f}", vmax=scale, cmap="magma"
        )
    figure.colorbar(handle, ax=axes[0], fraction=0.046, label="|error| / peak")


# The phantom: axial slices of BrainWeb subjects turned into
# T1-weighted spin-echo images with a smooth phase, as in lesson 11.
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
SIZE = 96
MARGIN = 0.25
TR, TE = 600.0, 12.0  # ms


def phantom_tissues(subject):
    """Selected fuzzy tissue memberships and illustrative relaxation/PD values."""
    tables = Path(brainweb_dl.__file__).parent / "data"
    version = 1 if subject == 0 else 20
    with (tables / f"brainweb{version}_tissues.csv").open() as stream:
        entries = list(csv.DictReader(stream))

    # BrainWeb v1 and v2 have different tissue labels. Select each dataset's
    # non-background, non-skull entries and read the appropriate channel indices.
    selected = [row for row in entries if row["ID"] not in ("bck", "skl")]
    labels = [int(row["Label"]) for row in selected]
    # The v2 tables do not include PD. Assign illustrative relative densities:
    # common brain tissues use the v1 values; other retained tissues use unity.
    pd_v2 = {"gry": 0.86, "wht": 0.77}
    tissue = {
        "T1": np.array([float(row["T1 (ms)"]) for row in selected], dtype=np.float32),
        "T2": np.array([float(row["T2 (ms)"]) for row in selected], dtype=np.float32),
        "PD": np.array(
            [
                float(row["PD (ms)"]) if version == 1 else pd_v2.get(row["ID"], 1.0)
                for row in selected
            ],
            dtype=np.float32,
        ),
    }
    if version == 1:
        volume = get_mri(sub_id=subject, contrast="fuzzy")[..., labels]
    else:
        # The 20-subject dataset is at 0.5 mm. Load channels independently
        # on a 1 mm grid rather than materializing its full-resolution 4D array.
        path = brainweb_dl.get_brainweb20(subject, segmentation="fuzzy")
        proxy = nib.load(str(path)).dataobj
        volume = (
            np.stack(
                [np.asarray(proxy[::2, ::2, ::2, label], dtype=np.float32) for label in labels],
                axis=-1,
            )
            / 4095.0
        )
    return volume, tissue


grid_y, grid_x = torch.meshgrid(
    torch.linspace(-1.0, 1.0, SIZE), torch.linspace(-1.0, 1.0, SIZE), indexing="ij"
)
phase = torch.exp(0.8j * (grid_x**2 - 0.5 * grid_y**2))


def brain_slices(subject, count):
    """``count`` axial slices of a BrainWeb subject as complex spin-echo images."""
    volume, tissue = phantom_tissues(subject)
    tissue_signal = tissue["PD"] * (1 - np.exp(-TR / tissue["T1"])) * np.exp(-TE / tissue["T2"])
    first, last = int(0.33 * volume.shape[0]), int(0.62 * volume.shape[0])
    made = []
    for index in np.linspace(first, last, count).astype(int):
        fractions = np.flipud(volume[index]).copy()
        occupied = np.nonzero(fractions.sum(-1) > 0.5)
        middle = [int((axis.min() + axis.max()) / 2) for axis in occupied]
        half = int(round((1 + MARGIN) * max(axis.max() - axis.min() for axis in occupied) / 2))
        source = tuple(
            slice(max(0, c - half), min(n, c + half)) for c, n in zip(middle, fractions.shape[:2])
        )
        box = np.zeros((2 * half, 2 * half, fractions.shape[-1]), dtype=np.float32)
        box[
            tuple(slice(s.start - (c - half), s.stop - (c - half)) for s, c in zip(source, middle))
        ] = fractions[source]
        memberships = torch.nn.functional.interpolate(
            torch.as_tensor(box).permute(2, 0, 1)[None], size=(SIZE, SIZE), mode="area"
        )[0]
        signal = (memberships * torch.as_tensor(tissue_signal)[:, None, None]).sum(0)
        made.append(((signal / signal.max().clamp(min=1e-6)) * phase).to(torch.complex64))
    return made


# sphinx_gallery_end_ignore

# %%
# Data
# ----
#
# Train on BrainWeb [#brainweb]_ subject 0 with the Cartesian
# acquisition of :doc:`02-staged-training`. Split sixteen slices of
# subject 4 into eight calibration and eight evaluation slices.
# This restricts the empirical test to one subject; it does not yield
# independent subject-level calibration and test cohorts.
# Each subject uses its own dataset's tissue-label map and T1/T2 values.
# Relative proton densities for BrainWeb v2 are illustrative assignments,
# since its tissue table does not supply PD. The signal is the
# membership-weighted sum of the tissue-specific spin-echo signals.
import lightning
import torch

import bartorch
import bartorch.tools as bt

from bartorch import learning, linop, optim, priors
from torch.utils.data import DataLoader

COILS = 8
ITERATIONS = 4
ACCELERATION = 4
EPOCHS = 8
DROPOUT = 0.1
NOISE = 0.02

_ = torch.manual_seed(0)

train_images = brain_slices(subject=0, count=24)
valid_images = brain_slices(subject=4, count=16)

coils = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities = coils / bartorch.rss(coils, axes=(0,), keepdim=True)

ky = torch.arange(SIZE) - SIZE / 2
density = torch.exp(-0.5 * (ky / (SIZE / 6)) ** 2)
chance = density / density.sum() * (SIZE / ACCELERATION)
draw = torch.rand(SIZE, generator=torch.Generator().manual_seed(1))
lines = draw < chance
lines[SIZE // 2 - 4 : SIZE // 2 + 4] = True
pattern = lines.to(torch.complex64)[:, None].expand(SIZE, SIZE).contiguous()
A = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=pattern)

generator = torch.Generator().manual_seed(3)


def measure(x):
    noise = torch.randn(A.oshape, dtype=torch.complex64, generator=generator)
    return A(x) + NOISE * noise * pattern


kspace = {
    "train": [measure(x) for x in train_images],
    "valid": [measure(x) for x in valid_images],
}

# %%
# Monte Carlo dropout
# -------------------
#
# Train the iteration-conditioned unrolled network against reference
# images, using dropout in its U-Net residual blocks. At inference,
# retaining dropout creates stochastic reconstructions from the same
# data.
torch.manual_seed(0)
network = learning.UNet(
    2,
    spatial=2,
    widths=(16, 32, 64),
    steps=True,
    dropout=DROPOUT,
)
prior = priors.ImplicitPrior(learning.ComplexNet(network, spatial=2), step=True)
block = optim.ISTBlock(prior, step=1.0)
block.step.requires_grad_()
model = learning.Unrolled(block, iterations=ITERATIONS, checkpoint=True)

pairs = {
    "train": zip(train_images, kspace["train"]),
    "valid": zip(valid_images[:8], kspace["valid"]),
}
train_items = [{"y": y, "A": A, "target": x} for x, y in pairs["train"]]
valid_items = [{"y": y, "A": A, "target": x} for x, y in pairs["valid"]]
trainer = lightning.Trainer(
    max_epochs=EPOCHS,
    accelerator="cpu",
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    enable_progress_bar=False,
)
trainer.fit(
    learning.Reconstruction(model, "end-to-end", lr=1e-3),
    DataLoader(train_items, batch_size=4, shuffle=True, collate_fn=list),
    DataLoader(valid_items, batch_size=4, collate_fn=list),
)

# %%
# Reconstruction spread
# ---------------------
#
# :func:`~bartorch.learning.moments` returns the mean and voxel-wise
# sample variance across repeated calls. Keep the network in
# evaluation mode except for dropout modules, which remain stochastic.
model.eval()
dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]


def with_dropout(y):
    for module in dropouts:
        module.train()
    try:
        return model(y, A)
    finally:
        for module in dropouts:
            module.eval()


# %%
# For the second variability measure, use the deterministic network
# and random subsets of the acquired lines selected by
# :func:`~bartorch.learning.split`. This tests sensitivity to data
# subsampling and does not model all sources of measurement uncertainty.
acquired = lines.float()[:, None]


def from_a_subset(y):
    keep, _ = learning.split(acquired, 0.2, keep=(8, 1))
    kept = (pattern * keep).to(torch.complex64)
    subset = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=kept)
    return model(y * keep, subset)


spreads = {}
for name, reconstruct in (
    ("dropout", with_dropout),
    ("k-space subsets", from_a_subset),
):
    means, deviations = [], []
    for y in kspace["valid"]:
        mean, variance = learning.moments(lambda: reconstruct(y), samples=8)
        means.append(mean)
        deviations.append(variance.sqrt())
    spreads[name] = (torch.stack(means), torch.stack(deviations))

truth = torch.stack(valid_images)
head = truth.abs() > 0.05

# %%
# Empirical interval calibration
# ------------------------------
#
# For each spread, calculate the absolute error divided by spread
# within the calibration mask. :func:`~bartorch.learning.calibrate`
# returns the corresponding finite-sample corrected empirical quantile.
# Multiply this factor by the spread and evaluate the fraction of
# errors within the resulting interval on the other slices.
# The conformal marginal guarantee requires exchangeable scores;
# this voxel-pooled, single-subject experiment does not validate
# that requirement.
COVERAGE = 0.9
calibration, test = slice(0, 8), slice(8, 16)


def calibrated(mean, deviation, coverage=COVERAGE):
    """The factor, and the coverage it reaches on the test slices."""
    error = (mean - truth).abs()
    on, off = head[calibration], head[test]
    factor = learning.calibrate(
        error[calibration][on],
        deviation[calibration][on],
        coverage,
    )
    inside = error[test] <= factor * deviation[test]
    return factor, float(inside[off].float().mean())


# sphinx_gallery_start_ignore
for name, (mean, deviation) in spreads.items():
    factor, reached = calibrated(mean, deviation)
    error = (mean - truth).abs()
    correlation = torch.corrcoef(
        torch.stack([error[test][head[test]], deviation[test][head[test]]])
    )[0, 1]
    print(
        f"{name:>16}: factor {factor:6.2f}, coverage {reached:.3f}"
        f" (asked {COVERAGE}), correlation of error and spread {float(correlation):.2f}"
    )
# sphinx_gallery_end_ignore

# %%
# Compare measured coverage, interval width and error-spread
# correlation. A calibration factor rescales the spread globally
# and can achieve appropriate aggregate coverage even if the
# individual interval widths are weakly associated with absolute
# error.

# sphinx_gallery_start_ignore
row = 12
figure, axes = panels(2, 2, bar=True)
top = float(truth[row].abs().max())
show(axes[0, 0], spreads["dropout"][0][row], "dropout mean", vmax=top)
error = (spreads["dropout"][0][row] - truth[row]).abs()
scale = float(error.max())
handle = show(axes[0, 1], error, "|error|", vmax=scale, cmap="magma")
figure.colorbar(
    handle, ax=axes.ravel().tolist(), fraction=0.046, label="|error|, interval half-width"
)
for column, name in enumerate(spreads):
    mean, deviation = spreads[name]
    factor, _ = calibrated(mean, deviation)
    show(
        axes[1, column], factor * deviation[row], f"90% interval, {name}", vmax=scale, cmap="magma"
    )
plt.show()
# sphinx_gallery_end_ignore

# %%
# Dropout and k-space subsampling induce different spatial patterns
# of variability. Compare their maps with absolute error. Limited
# error-spread correlation means that the intervals can be too wide
# in some regions and too narrow in others, even if aggregate
# coverage is close to its target.
#
# Target coverage
# ---------------
#
# Recompute the calibration factor for three target coverage levels
# and evaluate each on the held-out slices. No new reconstruction
# is required.
mean, deviation = spreads["k-space subsets"]
for coverage in (0.5, 0.8, 0.95):
    factor, reached = calibrated(mean, deviation, coverage)
    print(f"asked {coverage:.2f}: factor {factor:5.2f}, reached {reached:.3f}")

# %%
# The calibration factor increases with the target quantile.
# Test coverage is measured rather than guaranteed for these
# correlated voxels. Assess coverage on genuinely independent
# subjects and choose a calibration unit and score matched to
# the intended prediction claim before drawing population-level
# conclusions.

# %%
#
# References
# ----------
#
# .. [#gal] Gal Y, Ghahramani Z. Dropout as a Bayesian approximation:
#    representing model uncertainty in deep learning. *Proc Int Conf Mach
#    Learn* 48:1050-1059 (2016). https://proceedings.mlr.press/v48/gal16.html
#
# .. [#angelopoulos] Angelopoulos AN, Bates S. Conformal prediction: a gentle
#    introduction. *Found Trends Mach Learn* 16(4):494-591 (2023).
#    https://doi.org/10.1561/2200000101
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
