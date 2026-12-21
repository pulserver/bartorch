r"""
======================================
Staged training of an unrolled network
======================================

Train a four-iteration unrolled reconstruction network for simulated
accelerated Cartesian SENSE with staged training [#urman]_. Each
iteration applies a data-fidelity gradient step followed by an
iteration-conditioned convolutional network:

.. math::

   x^{k+1}=D_\theta\!\left(x^k-\tau A^H(Ax^k-y),\ k\right),

where :math:`A` is the encoding operator, :math:`y` is k-space,
:math:`\tau` is a learned step size and :math:`D_\theta` has shared
parameters across iterations. The iteration index conditions the
network's feature modulation.

Use three training stages: supervised denoiser pretraining, greedy
training with detached intermediate states [#gleam]_, and end-to-end
fine-tuning using gradient checkpointing. Greedy training and
checkpointing reduce activation memory relative to an ordinary
end-to-end backward pass.

**Learning objectives**

- Construct an unrolled SENSE network with iteration-specific denoisers.
- Train successive reconstruction stages and evaluate the final network.

**Prerequisites:** lesson 11, :doc:`../06-learning/02-modl-with-admm`.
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
# Training and validation data
# ----------------------------
#
# Simulate axial T1-weighted complex MR images (TR 600 ms, TE 12 ms)
# of two BrainWeb subjects [#brainweb]_. Use slices of subject 0
# for training and subject 4 for validation. A slice-random split
# could allow correlated or nearly identical neighboring slices of
# one subject to appear in both sets. The subject-level split avoids
# that leakage, but the small experiment is not a clinical
# generalization study.
# Each subject uses its own dataset's tissue-label map and T1/T2 values.
# Relative proton densities for BrainWeb v2 are illustrative assignments,
# since its tissue table does not supply PD. The signal is the
# membership-weighted sum of the tissue-specific spin-echo signals.
import lightning
import torch
import torchio

import bartorch
import bartorch.tools as bt

from bartorch import learning, linop, optim, priors
from monai.metrics import PSNRMetric, SSIMMetric
from torch.utils.data import DataLoader

COILS = 8
ITERATIONS = 4
ACCELERATION = 4
NOISE = 0.02

_ = torch.manual_seed(0)

train_images = brain_slices(subject=0, count=24)
valid_images = brain_slices(subject=4, count=8)

# %%
# Simulated acquisition
# ---------------------
#
# Use an eight-channel array and a variable-density Cartesian mask
# with nominal acceleration factor 4 and eight fully sampled
# central lines. A complex Gaussian noise term with standard
# deviation 0.02 relative to unit image amplitude is added to the
# encoded data. The realized acceleration depends on the number of
# selected phase encodes.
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

print(f"{len(train_images)} slices of subject 0, {len(valid_images)} of 4")
print(f"{int(lines.sum())} of {SIZE} phase encodes")

# %%
# Training dataset
# ----------------
#
# Represent each complex image as two real channels in a
# ``torchio`` subject. Apply spatial flips and rotations and
# a shared random complex gain with
# :class:`~bartorch.learning.RandomGain`. Simulate the acquired
# data from the augmented reference in the collate function to
# preserve consistency between images and k-space.
#
# The training item contains the acquired data, encoding operator,
# supervised reference and, where needed, the initial adjoint
# image. Do not apply independent nonlinear intensity transforms
# to the real and imaginary channels without considering their
# effect on complex signal.
augmentation = torchio.Compose(
    [
        learning.RandomGain(log_scale=0.2),
        torchio.RandomFlip(axes=(0,), flip_probability=0.5),
        torchio.RandomAffine(
            scales=0,
            degrees=(0, 0, 0, 0, -8, 8),
            translation=0,
        ),
    ]
)


def subjects(images):
    made = []
    for x in images:
        image = torchio.ScalarImage(tensor=learning.as_real(x)[..., None])
        made.append(torchio.Subject(image=image))
    return made


def measured(x, generator=None):
    """One item: k-space of ``x``, the operator, the reference, ``A^H y``."""
    noise = torch.randn(A.oshape, dtype=torch.complex64, generator=generator)
    y = A(x) + NOISE * noise * pattern
    return {"y": y, "A": A, "target": x, "x0": A.H(y)}


def collate(batch):
    images = [s["image"][torchio.DATA][..., 0] for s in batch]
    return [measured(learning.as_complex(x)) for x in images]


train_loader = DataLoader(
    torchio.SubjectsDataset(subjects(train_images), transform=augmentation),
    batch_size=4,
    shuffle=True,
    collate_fn=collate,
)
generator = torch.Generator().manual_seed(2)
valid_items = [measured(x, generator) for x in valid_images]
valid_loader = DataLoader(valid_items, batch_size=4, collate_fn=list)

# %%
# Iteration-conditioned network
# -----------------------------
#
# The :class:`~bartorch.learning.UNet` is a 2D real-channel network
# conditioned on the iteration index (``steps=True``).
# :class:`~bartorch.learning.ComplexNet` converts the complex image
# to real channels and normalizes its peak magnitude around the
# network call; :class:`~bartorch.priors.ImplicitPrior` with
# ``step=True`` provides the iteration index. The residual
# network starts as the identity, so the untrained reconstruction
# reduces to a sequence of gradient steps.
network = learning.UNet(2, spatial=2, widths=(16, 32, 64), steps=True)
prior = priors.ImplicitPrior(learning.ComplexNet(network, spatial=2), step=True)
block = optim.ISTBlock(prior, step=1.0)
block.step.requires_grad_()

weights = sum(p.numel() for p in network.parameters())
print(f"{weights} weights, {2 * weights / 1e6:.2f} MB in half precision")

# %%
# Each stage uses :class:`~bartorch.learning.Reconstruction` as a
# Lightning training module with the appropriate objective and
# training items.


def trainer(epochs):
    return lightning.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )


# %%
# Denoiser pretraining
# --------------------
#
# Construct degraded images from the adjoint
# :math:`A^H y` and CG-SENSE after 2, 5 and 20 iterations.
# Associate each degradation level with an iteration index and
# train the denoiser against the corresponding reference image.
# The encoding is only used to generate these pairs.
STAGES = {0: 0, 2: 1, 5: 2, 20: 3}  # CG iterations -> iteration index

pairs = []
for x in train_images:
    item = measured(x)
    for iterations, index in STAGES.items():
        if iterations == 0:
            degraded = item["x0"]
        else:
            degraded = optim.cg(item["y"], A, maxiter=iterations)
        pairs.append({"input": degraded, "target": x, "step": index})

denoiser = learning.ComplexNet(network, spatial=2)
stage = learning.Reconstruction(denoiser, "denoiser", lr=2e-3)
trainer(15).fit(
    stage,
    DataLoader(pairs, batch_size=8, shuffle=True, collate_fn=list),
    DataLoader(pairs[:16], batch_size=8, collate_fn=list),
)

# %%
# Greedy training
# ---------------
#
# Train on the unrolled network's own iterates with
# ``detach=True``. Backpropagate a separate weighted loss at each
# iteration before proceeding to the next, releasing preceding-step
# activations. Later iterations receive greater loss weight. Greedy
# training does not backpropagate the final loss through the full
# sequence of prior iterates.
#
# Evaluate intermediate models by the mean magnitude PSNR and SSIM
# on validation slices.
psnr = PSNRMetric(max_val=1.0)
ssim = SSIMMetric(spatial_dims=2, data_range=1.0)
truth = torch.stack(valid_images)


def quality(images):
    made, reference = images.abs()[:, None], truth.abs()[:, None]
    return (
        float(psnr(made, reference).mean()),
        float(ssim(made, reference).mean()),
    )


def reconstruct(model):
    with torch.no_grad():
        return torch.stack([model(i["y"], A, i["x0"]) for i in valid_items])


greedy = learning.Unrolled(block, iterations=ITERATIONS, detach=True)
scores = {"untrained": None}
scores["denoiser pretrained"] = quality(reconstruct(greedy))

trainer(8).fit(
    learning.Reconstruction(greedy, "greedy", lr=1e-3),
    train_loader,
    valid_loader,
)
scores["greedy"] = quality(reconstruct(greedy))

# %%
# End-to-end fine-tuning
# ----------------------
#
# Compute the loss only on the final reconstruction. With
# ``checkpoint=True``, retain inter-iteration states and recompute
# intrastep activations during the backward pass. This reduces
# activation memory without detaching the iterations, provided
# the recomputation reproduces the forward calculation.
stack = learning.Unrolled(block, iterations=ITERATIONS, checkpoint=True)
trainer(4).fit(
    learning.Reconstruction(stack, "end-to-end", lr=3e-4),
    train_loader,
    valid_loader,
)
scores["end to end"] = quality(reconstruct(stack))

# %%
# Results
# -------
#
# The untrained stack (gradient descent) and conventional
# 20-iteration CG-SENSE provide baselines. Compare each trained
# stage against these baselines.
identity = priors.ImplicitPrior(lambda v: v)
gradient_steps = optim.ISTBlock(identity, step=1.0)
untrained = learning.Unrolled(gradient_steps, iterations=ITERATIONS)
scores["untrained"] = quality(reconstruct(untrained))
cg = torch.stack([optim.cg(i["y"], A, maxiter=20) for i in valid_items])
scores["CG SENSE, 20 iterations"] = quality(cg)

# sphinx_gallery_start_ignore
for name, (p, s) in scores.items():
    print(f"{name:>24}   PSNR {p:5.2f} dB   SSIM {s:.3f}")
print(f"learned step: {float(block.step.detach()):.3f}")
# sphinx_gallery_end_ignore

# %%
# The reported validation metrics characterize the successive
# training stages for this simulation. The denoiser's pretraining
# data use CG-SENSE iterates, which are not identical to the
# iterates subsequently produced by the unrolled network. The
# greedy stage exposes the network to the latter. With few images
# and epochs, neither metric nor the relative ordering should be
# taken as a general performance claim.

# sphinx_gallery_start_ignore
with torch.no_grad():
    shown = stack(valid_items[3]["y"], A, valid_items[3]["x0"])
compare(
    truth[3],
    {"CG-SENSE": cg[3], "unrolled, staged": shown},
    crop=(slice(22, 58), slice(30, 66)),
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Compare residual aliasing, spatially varying noise and error at
# tissue boundaries.
#
# Weight storage
# --------------
#
# Store a half-precision copy of the trained weights to reduce the
# checkpoint size. This introduces rounding; loading the weights
# back into a float32 model does not recover the discarded precision.
compact = {name: value.half() for name, value in stack.state_dict().items()}

fresh = learning.UNet(2, spatial=2, widths=(16, 32, 64), steps=True)
fresh_denoiser = learning.ComplexNet(fresh, spatial=2)
fresh_prior = priors.ImplicitPrior(fresh_denoiser, step=True)
restored = learning.Unrolled(optim.ISTBlock(fresh_prior), iterations=ITERATIONS)
restored.load_state_dict(compact)
print(f"restored: PSNR {quality(reconstruct(restored))[0]:5.2f} dB")

# %%
# Validation by iteration
# -----------------------
#
# Use :meth:`~bartorch.learning.Unrolled.steps` to compare the PSNR
# after each update for the trained and untrained stacks.
curves = {}
for name, model in (("staged", stack), ("untrained", untrained)):
    with torch.no_grad():
        runs = [list(model.steps(i["y"], A, i["x0"])) for i in valid_items]
    iterates = [torch.stack(images) for images in zip(*runs)]
    curves[name] = [quality(images)[0] for images in iterates]

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(0.75 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
for name, curve in curves.items():
    axis.plot(range(1, ITERATIONS + 1), curve, "o-", lw=1.8, label=name)
axis.axhline(scores["CG SENSE, 20 iterations"][0], color="C2", ls="--", label="CG-SENSE")
axis.set_xticks(range(1, ITERATIONS + 1))
axis.set_xlabel("iteration")
axis.set_ylabel("PSNR (dB)")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# PSNR along the unrolled sequence measures image fidelity to
# the simulated reference. It is not necessarily monotonic for
# every input, and is distinct from convergence of the data term.

# %%
#
# References
# ----------
#
# .. [#urman] Urman Y, Nishimura M, Abraham DR, Cao X, Setsompop K. Fully 3D unrolled
#    magnetic resonance fingerprinting reconstruction via staged pretraining and
#    implicit gridding. *Magn Reson Med* 96(5):2516-2529 (2026).
#    https://doi.org/10.1002/mrm.70500
#
# .. [#gleam] Wang K, Kellman M, Sandino CM, Zhang K, Vasanawala SS, Tamir JI,
#    Yu SX, Lustig M. Memory-efficient learning for high-dimensional MRI
#    reconstruction. *MICCAI* 2021, LNCS 12906:461-470.
#    https://doi.org/10.1007/978-3-030-87231-1_45
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
