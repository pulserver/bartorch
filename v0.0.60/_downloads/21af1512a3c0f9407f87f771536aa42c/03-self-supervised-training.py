r"""
============================
Training without a reference
============================

Train an unrolled SENSE network from undersampled k-space without
using fully sampled targets. Self-supervised learning via data
undersampling (SSDU) [#ssdu]_ splits the acquired phase encodes
:math:`\Omega` into disjoint reconstruction and loss subsets
:math:`\Theta` and :math:`\Lambda`. The latter defines a
held-out k-space prediction loss:

.. math::

   \mathcal{L} =
    \frac{\|y_\Lambda-A_\Lambda f_\theta(y_\Theta)\|_2}
    {\|y_\Lambda\|_2}
    +\frac{\|y_\Lambda-A_\Lambda f_\theta(y_\Theta)\|_1}
    {\|y_\Lambda\|_1},

where :math:`f_\theta` is the unrolled network and
:math:`A_\Lambda` encodes the reconstruction at the held-out
samples. Draw different splits during training [#multimask]_.
At inference use all acquired samples. Compare this training
procedure against fully supervised training and CG-SENSE.

**Learning objectives**

- Split acquired k-space into disjoint reconstruction and loss subsets.
- Train an unrolled network using held-out k-space prediction rather than
  reference images.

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
# Simulated data
# --------------
#
# Use BrainWeb [#brainweb]_ subject 0 for training and subject 4 for
# validation, with eight simulated coils and the variable-density
# undersampling pattern of :doc:`02-staged-training`. Fully sampled
# images are used to simulate the acquired data, to train the supervised
# comparison, and to evaluate both methods. No image references are
# used in the self-supervised loss.
# Each subject uses its own dataset's tissue-label map and T1/T2 values.
# Relative proton densities for BrainWeb v2 are illustrative assignments,
# since its tissue table does not supply PD. The signal is the
# membership-weighted sum of the tissue-specific spin-echo signals.
import lightning
import torch

import bartorch
import bartorch.tools as bt

from bartorch import learning, linop, optim, priors
from monai.metrics import PSNRMetric, SSIMMetric
from torch.utils.data import DataLoader

COILS = 8
ITERATIONS = 4
ACCELERATION = 4
EPOCHS = 16
NOISE = 0.02

_ = torch.manual_seed(0)

train_images = brain_slices(subject=0, count=24)
valid_images = brain_slices(subject=4, count=8)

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
# Sample splitting
# ----------------
#
# Since the Cartesian readouts are fully sampled, split entire
# phase-encoding lines with :func:`~bartorch.learning.split`.
# Select the held-out fraction from acquired lines outside the
# eight central lines. Keep this central region in the reconstruction
# subset for every split.
acquired = lines.float()[:, None]
split_seed = torch.Generator().manual_seed(0)
keep, held = learning.split(acquired, 0.25, keep=(8, 1), generator=split_seed)
print(
    f"{int(acquired.sum())} acquired lines: {int(keep.sum())} to reconstruct "
    f"from, {int(held.sum())} held out"
)

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 1.6))
for lane, (row, colour) in enumerate(
    zip((acquired[:, 0], keep[:, 0], held[:, 0]), ("0.55", "C0", "C1"))
):
    lines_in = torch.nonzero(row).ravel().numpy()
    axis.bar(lines_in, 0.8, bottom=lane - 0.4, width=0.85, color=colour)
axis.set_yticks([0, 1, 2], [r"acquired $\Omega$", r"reconstruct $\Theta$", r"held out $\Lambda$"])
axis.set_ylim(2.6, -0.6)
axis.set_xlim(-1, SIZE)
axis.set_xlabel("phase-encode line $k_y$")
for side in ("top", "right", "left"):
    axis.spines[side].set_visible(False)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Training objectives
# -------------------
#
# Train two unrolled models from the same initialization for the same
# number of epochs. The supervised training items contain a
# ``target``; the SSDU items supply the acquired sampling
# ``pattern`` instead. :class:`~bartorch.learning.Reconstruction`
# restricts the encoding and data to the reconstruction subset,
# using the held-out subset for the loss. Its validation loss uses
# a fixed split.


def unrolled():
    torch.manual_seed(0)
    network = learning.UNet(2, spatial=2, widths=(16, 32, 64), steps=True)
    denoiser = learning.ComplexNet(network, spatial=2)
    block = optim.ISTBlock(priors.ImplicitPrior(denoiser, step=True), step=1.0)
    block.step.requires_grad_()
    return learning.Unrolled(block, iterations=ITERATIONS, checkpoint=True)


def items(part, supervised):
    images = train_images if part == "train" else valid_images
    made = []
    for x, y in zip(images, kspace[part]):
        item = {"y": y, "A": A}
        if supervised:
            item["target"] = x
        else:
            item["pattern"] = acquired
        made.append(item)
    return made


models = {}
for name, supervised in (("supervised", True), ("self-supervised", False)):
    models[name] = unrolled()
    trainer = lightning.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    stage = learning.Reconstruction(
        models[name],
        "end-to-end",
        lr=1e-3,
        fraction=0.25,
        split_options={"keep": (8, 1)},
    )
    trainer.fit(
        stage,
        DataLoader(
            items("train", supervised),
            batch_size=4,
            shuffle=True,
            collate_fn=list,
        ),
        DataLoader(items("valid", supervised), batch_size=4, collate_fn=list),
    )

# %%
# Results
# -------
#
# At inference reconstruct using all acquired lines. Score the
# magnitude images against the simulated reference of the validation
# subject with PSNR and SSIM and compare with CG-SENSE.
psnr = PSNRMetric(max_val=1.0)
ssim = SSIMMetric(spatial_dims=2, data_range=1.0)
truth = torch.stack(valid_images).abs()[:, None]


def quality(images):
    made = images.abs()[:, None]
    return float(psnr(made, truth).mean()), float(ssim(made, truth).mean())


results = {}
with torch.no_grad():
    for name, model in models.items():
        results[name] = torch.stack([model(y, A) for y in kspace["valid"]])
results["CG SENSE, 20 iterations"] = torch.stack(
    [optim.cg(y, A, maxiter=20) for y in kspace["valid"]]
)

# sphinx_gallery_start_ignore
for name, made in results.items():
    p, s = quality(made)
    print(f"{name:>24}   PSNR {p:5.2f} dB   SSIM {s:.3f}")
# sphinx_gallery_end_ignore

# %%
# The supervised network learns from the full reference images.
# The self-supervised loss is restricted to held-out acquired
# samples and supplies no direct target for samples that were
# never acquired. The comparison illustrates the effect of this
# difference for the particular simulation and amount of training.

# sphinx_gallery_start_ignore
compare(
    valid_images[5],
    {
        "CG-SENSE": results["CG SENSE, 20 iterations"][5],
        "supervised": results["supervised"][5],
        "self-supervised": results["self-supervised"][5],
    },
    crop=(slice(22, 58), slice(30, 66)),
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare the residual noise and aliasing structures in the
# difference maps.
#
# Sensitivity to the held-out fraction
# ------------------------------------
#
# For both trained networks, repeat inference on the reconstruction
# subset :math:`\Theta` rather than the full acquired subset
# :math:`\Omega`. This evaluates the influence of using input
# sampling similar to that seen during SSDU training.
subset = linop.CartesianSense(
    sensitivities, (SIZE, SIZE), pattern=(pattern * keep).to(torch.complex64)
)
from_theta = {}
with torch.no_grad():
    for name, model in models.items():
        made = [model(y * keep, subset) for y in kspace["valid"]]
        from_theta[name] = torch.stack(made)

# sphinx_gallery_start_ignore
for name, made in from_theta.items():
    print(
        f"{name:>16}: PSNR {quality(results[name])[0]:5.2f} dB from Omega, "
        f"{quality(made)[0]:5.2f} dB from Theta"
    )
# sphinx_gallery_end_ignore

# %%
# Compare changes in PSNR on the reduced acquisition. This test
# does not measure performance if a different sampling pattern
# or acceleration is used in training.

# %%
#
# References
# ----------
#
# .. [#ssdu] Yaman B, Hosseini SAH, Moeller S, Ellermann J, Ugurbil K, Akcakaya M.
#    Self-supervised learning of physics-guided reconstruction neural networks
#    without fully sampled reference data. *Magn Reson Med* 84(6):3172-3191
#    (2020). https://doi.org/10.1002/mrm.28378
#
# .. [#multimask] Yaman B, Hosseini SAH, Moeller S, Ellermann J, Ugurbil K,
#    Akcakaya M. Multi-mask self-supervised learning for physics-guided neural
#    networks in highly accelerated magnetic resonance imaging. *NMR Biomed*
#    35(12):e4798 (2022). https://doi.org/10.1002/nbm.4798
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
