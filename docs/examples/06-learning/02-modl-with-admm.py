r"""
================================
11. Training an unrolled network
================================

In lesson 10 the proximal step of ADMM was a denoiser pretrained on
photographs, never trained on MR images or on the residual aliasing of an
undersampled scan. In this lesson you train the denoiser through the
iteration: a fixed number of ADMM steps is unrolled into one network, which
is fitted end to end against fully sampled images.

This is MoDL [#modl]_. The encoding model, the SENSE operator :math:`A` with
its coil sensitivities, Fourier transform and sampling pattern, stays fixed,
and the network is trained only for the part of the image that the data
leave undetermined. As
published, MoDL alternates a learned denoiser :math:`D_w` and a
data-consistency step (half-quadratic splitting):

.. math::

   z^{k} &= D_w(x^{k}) \\
   x^{k+1} &= \arg\min_x \; \|A x - y\|_2^2 + \lambda \|x - z^{k}\|_2^2.

The second line is a conjugate-gradient solve of
:math:`(A^H A + \lambda) x = A^H y + \lambda z^{k}`. ADMM [#boyd]_ is the same
splitting with a dual variable :math:`u` carried along,

.. math::

   x^{k+1} &= \arg\min_x \; \|A x - y\|_2^2 + \rho \|x - z^{k} + u^{k}\|_2^2 \\
   z^{k+1} &= D_w(x^{k+1} + u^{k}) \\
   u^{k+1} &= u^{k} + x^{k+1} - z^{k+1},

so MoDL is ADMM with :math:`u` held at zero. The dual variable accumulates
the mismatch between the data-consistent and the denoised image, so that a
fixed point satisfies the data constraint rather than a penalized version of
it.

:class:`bartorch.optim.ADMMBlock` is one step of BART's ``admm.c``,
conjugate-gradient x-update included, and :class:`bartorch.learning.Unrolled`
repeats it. The network enters the proximal step through
:class:`bartorch.priors.ImplicitPrior`, as the pretrained one did in lesson
10, and :math:`\rho` is trained with its weights.

**Learning objectives**

- Put a network in the proximal step of :class:`bartorch.optim.ADMMBlock`
  through :class:`bartorch.priors.ImplicitPrior`.
- Unroll the iteration with :class:`bartorch.learning.Unrolled` and train it
  end to end with ``lightning``, on data held and augmented by ``torchio``.
- Cut the memory of a deeper unrolled network with checkpointing or
  per-iteration training.

Previous: :doc:`01-plug-and-play`. Next: the :doc:`Tours </gallery/tours>`,
where you continue with standalone topics; the learning workflows among them
cover networks for complex volumes,
staged and self-supervised training, annealed plug-and-play and
uncertainty.
"""

# %%

# sphinx_gallery_start_ignore
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

WIDTH = 7.8  # inches, the width of the documentation column


def panels(columns, rows=1, width=WIDTH, bar=False):
    """A row (or grid) of frameless square image panels, with room for a
    colorbar if ``bar``."""
    side = (width - (0.9 if bar else 0.0)) / columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(width, rows * side + 0.5))
    for axis in axes.flat:
        axis.set_axis_off()
    return figure, axes


def show(axis, values, title=None, vmax=None, cmap="gray", vmin=0.0):
    """One panel, of a magnitude by default."""
    values = values.detach().abs().cpu().numpy() if hasattr(values, "detach") else values
    handle = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    if title is not None:
        axis.set_title(title)
    return handle


def outline(axis, crop):
    """Mark the region ``crop`` that a later figure enlarges."""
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


def scaled(estimate, reference):
    """``estimate`` scaled to ``reference`` in the least-squares sense."""
    a, b = estimate.detach().abs().double().cpu(), reference.detach().abs().double().cpu()
    return (float((a * b).sum() / (a * a).sum()) * a).float()


# The training images: axial slices of one BrainWeb [#brainweb]_ subject,
# each turned into a T1-weighted spin-echo image with a smooth phase.
import csv
from pathlib import Path

import brainweb_dl
import numpy as np
from brainweb_dl import get_mri

import torch

SIZE = 128
SLICES = 32  # axial slices taken from the volume
TISSUES = (1, 2, 3, 4, 5, 6, 8)
MARGIN = 0.25
FIRST = 60  # the first axial slice taken, above the skull base
STEP = 3  # slices apart, so that neighbours are not near-duplicates
TR, TE = 600.0, 12.0  # ms

table = Path(brainweb_dl.__file__).parent / "data" / "brainweb1_tissues.csv"
entries = list(csv.DictReader(table.open()))
tissue_t1 = np.array([float(row["T1 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_t2 = np.array([float(row["T2 (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]
tissue_pd = np.array([float(row["PD (ms)"]) for row in entries], dtype=np.float32)[list(TISSUES)]

volume = get_mri(sub_id=0, contrast="fuzzy")

grid_y, grid_x = torch.meshgrid(
    torch.linspace(-1.0, 1.0, SIZE), torch.linspace(-1.0, 1.0, SIZE), indexing="ij"
)
phase = torch.exp(0.8j * (grid_x**2 - 0.5 * grid_y**2))


def _slice_image(index):
    """One axial slice as the complex image a spin-echo acquisition would measure."""
    fractions = np.flipud(volume[index])[..., list(TISSUES)].copy()
    occupied = np.nonzero(fractions.sum(-1) > 0.5)
    middle = [int((axis.min() + axis.max()) / 2) for axis in occupied]
    half = int(round((1 + MARGIN) * max(axis.max() - axis.min() for axis in occupied) / 2))
    source = tuple(
        slice(max(0, c - half), min(n, c + half)) for c, n in zip(middle, fractions.shape[:2])
    )
    box = np.zeros((2 * half, 2 * half, fractions.shape[-1]), dtype=np.float32)
    box[tuple(slice(s.start - (c - half), s.stop - (c - half)) for s, c in zip(source, middle))] = (
        fractions[source]
    )
    memberships = torch.nn.functional.interpolate(
        torch.as_tensor(box).permute(2, 0, 1)[None],
        size=(SIZE, SIZE),
        mode="bilinear",
        align_corners=False,
    )[0]

    weights = memberships * torch.as_tensor(tissue_pd)[:, None, None]
    share = weights.sum(0).clamp(min=1e-6)
    T1 = (weights * torch.as_tensor(tissue_t1)[:, None, None]).sum(0) / share
    T2 = (weights * torch.as_tensor(tissue_t2)[:, None, None]).sum(0) / share
    density = weights.sum(0) / weights.sum(0).max().clamp(min=1e-6)

    recovery = 1 - torch.exp(-TR / T1.clamp(min=1e-3))
    signal = density * recovery * torch.exp(-TE / T2.clamp(min=1e-3))
    signal = torch.where(T1 > 0, signal, torch.zeros(()))
    return ((signal / signal.max().clamp(min=1e-6)) * phase).to(torch.complex64)


images = [_slice_image(FIRST + STEP * k) for k in range(SLICES)]
# sphinx_gallery_end_ignore

# %%
# Training images
# ---------------
#
# You need fully sampled images to train against. Here they are 32 axial
# slices of one BrainWeb subject [#brainweb]_, rendered as
# :math:`T_1`-weighted spin-echo images with a smooth phase, as in lesson 2;
# the code is hidden. You split them by position, not at random: the first 24
# train and the last 8 validate, so that no validation slice has a
# near-duplicate neighbour in the training set.
#
# One subject, 24 slices and one sampling pattern are a phantom, not a
# training set. The trained weights are not expected to generalise; the
# lesson is about the construction.
import lightning
import torch
import torchio

import bartorch
import bartorch.tools as bt

from bartorch import learning, linop, optim, priors
from monai.metrics import PSNRMetric, SSIMMetric
from torch.utils.data import DataLoader

_ = torch.manual_seed(0)

# The operator, its data and the network are on one device: the card when
# there is one.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {DEVICE}")

train_images = images[:24]
valid_images = images[24:]
print(f"{len(train_images)} slices to train, {len(valid_images)} to validate")

# %%
# The acquisition
# ---------------
#
# Eight channels of BART's analytical head coil and a variable-density random
# undersampling of the phase encodes, with the central 8 always acquired. The
# pattern is the same for every slice, so one operator serves the whole
# dataset. If each item had its own pattern, you would need one operator per
# item.
COILS = 8
ACCELERATION = 4
CENTRE = 8  # phase encodes always acquired

sensitivities = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities /= bartorch.rss(sensitivities, axes=(0,), keepdim=True)

# sphinx_gallery_start_ignore
encodes = torch.arange(SIZE) - SIZE / 2
density = torch.exp(-0.5 * (encodes / (SIZE / 6)) ** 2)
density = density / density.sum() * (SIZE / ACCELERATION)
lines = torch.rand(SIZE, generator=torch.Generator().manual_seed(1)) < density
lines[SIZE // 2 - CENTRE // 2 : SIZE // 2 + CENTRE // 2] = True
# sphinx_gallery_end_ignore
pattern = lines.to(torch.complex64)[:, None].expand(SIZE, SIZE).contiguous().to(DEVICE)
sensitivities = sensitivities.to(DEVICE)

A = linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=pattern)
print(f"{int(lines.sum())} of {SIZE} phase encodes")
print(f"A: {A.ishape} -> {A.oshape}")

# %%
# The k-space of a slice is :math:`A x` plus complex Gaussian noise. ``A`` is
# built for one image, so you apply it to a batch item by item. The blocks in
# :mod:`bartorch.optim` do the same inside, which is why the network below
# accepts a batch even though the operator does not. ``measure`` also returns
# :math:`A^H y`, the image the unrolled network starts from.
NOISE = 0.005


def measure(images, generator=None):
    """Images, their noisy k-space and the adjoint reconstructions."""
    x = torch.stack(list(images)).to(DEVICE)
    y = torch.stack([A(item) for item in x])
    noise = torch.randn(y.shape, dtype=torch.complex64, generator=generator).to(DEVICE)
    y = y + NOISE * noise
    return x, y, torch.stack([A.H(item) for item in y])


# sphinx_gallery_start_ignore
_, _, example = measure(valid_images[:1], torch.Generator().manual_seed(3))
figure, axes = panels(4)
for axis, (name, slice_) in zip(
    axes[0],
    (("training", train_images[0]), ("training", train_images[12])),
):
    show(axis, slice_, name, vmax=1.0)
show(axes[0, 2], pattern.real, "sampling pattern", vmax=1.0)
show(axes[0, 3], scaled(example[0], valid_images[0]), "validation, $A^H y$", vmax=1.0)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Two training slices, the sampling pattern (phase encoding vertical), and
# what the network starts from on a validation slice: :math:`A^H y`, with the
# aliasing of the random undersampling and the noise.
#
# The dataset
# -----------
#
# ``torchio`` holds the images and augments them. Its ``ScalarImage`` wants
# a real tensor of shape ``(channels, width, height, depth)``;
# :func:`bartorch.learning.as_real` and :func:`~bartorch.learning.as_complex`
# convert between that and a complex image, with the real and imaginary parts
# as the two channels and the slice as a volume one voxel deep.
#
# Why ``torchio`` and not a plain list? It draws one random transform per
# subject and applies it to every image of that subject, so anything that has
# to stay registered with the image (coil sensitivities, parameter maps) is
# transformed with it. Here each subject holds one image, and the transform is
# a flip and a rotation of at most eight degrees: the tissue the denoiser
# learns stays the same, its orientation varies.
augmentation = torchio.Compose(
    [
        torchio.RandomFlip(axes=(0,), flip_probability=0.5),
        torchio.RandomAffine(
            scales=0,
            degrees=(0, 0, 0, 0, -8, 8),
            translation=0,
        ),
    ]
)


def subjects(images):
    return [
        torchio.Subject(image=torchio.ScalarImage(tensor=real))
        for real in (learning.as_real(image)[..., None] for image in images)
    ]


def collate(batch):
    """Simulate k-space for a batch of subjects."""
    planes = (subject["image"][torchio.DATA][..., 0] for subject in batch)
    return measure(learning.as_complex(plane) for plane in planes)


train_loader = DataLoader(
    torchio.SubjectsDataset(subjects(train_images), transform=augmentation),
    batch_size=2,
    shuffle=True,
    collate_fn=collate,
)
valid_loader = DataLoader(
    torchio.SubjectsDataset(subjects(valid_images)),
    batch_size=2,
    collate_fn=collate,
)

# %%
# The network
# -----------
#
# Three objects:
#
# * ``deepinv``'s ``DnCNN`` [#dncnn]_, a residual convolutional denoiser of
#   the family MoDL's own five-layer network belongs to. It is a plain
#   ``nn.Module`` on real images.
# * :class:`~bartorch.priors.ImplicitPrior` presents it as a regularization
#   term. ``spatial=2, channels=2`` sets the layout: real and imaginary
#   parts as two channels, the batch axes folded, and each image scaled to
#   unit peak modulus around the call.
# * :class:`~bartorch.learning.Unrolled` applies the ADMM step ``ITERATIONS``
#   times. One block is shared by every iteration, which is MoDL's weight
#   sharing, and ``rho``, MoDL's :math:`\lambda`, is made trainable.
#
# ``alpha=1.0`` turns off BART's over-relaxation, so the step is the iteration
# written at the top; ``cg_maxiter`` is the budget of the x-update, MoDL's
# ten conjugate-gradient steps.
from deepinv.models import DnCNN

ITERATIONS = 5  # unrolled steps, MoDL's K


def modl():
    """An unrolled network, and the block it shares."""
    network = DnCNN(in_channels=2, out_channels=2, depth=5, pretrained=None)
    prior = priors.ImplicitPrior(network, spatial=2, channels=2)
    block = optim.ADMMBlock(prior, rho=0.05, alpha=1.0, cg_maxiter=10)
    block.rho.requires_grad_()
    return learning.Unrolled(block, iterations=ITERATIONS), block


model, block = modl()
learned = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{learned} learned values, shared by all {ITERATIONS} iterations")
print(f"rho starts at {float(block.rho.detach()):.3f}")

# %%
# Training
# --------
#
# ``lightning`` runs the loop, and the module is an ordinary supervised one:
# a forward pass, a loss against the fully sampled image, and metrics from
# ``monai``. The loss is computed on a tensor and requires nothing of the
# reconstruction that produced it. The gradient is propagated through the
# denoiser, the conjugate-gradient solves and :math:`\rho`.
EPOCHS = 15

psnr = PSNRMetric(max_val=1.0)
ssim = SSIMMetric(spatial_dims=2, data_range=1.0)


class Reconstruction(lightning.LightningModule):
    """Supervised training of an unrolled network."""

    def __init__(self, model, lr=1e-3):
        super().__init__()
        self.model = model
        self.lr = lr

    def forward(self, y, start):
        return self.model(y, A, x0=start)

    def training_step(self, batch, index):
        x, y, start = batch
        loss = (self(y, start) - x).abs().square().mean()
        self.log("loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, index):
        x, y, start = batch
        out = self(y, start).abs()[:, None]
        self.log("psnr", psnr(out, x.abs()[:, None]).mean(), prog_bar=True)
        self.log("ssim", ssim(out, x.abs()[:, None]).mean(), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


trainer = lightning.Trainer(
    max_epochs=EPOCHS,
    accelerator="gpu" if DEVICE.type == "cuda" else "cpu",
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    gradient_clip_val=1.0,
)
trainer.fit(Reconstruction(model), train_loader, valid_loader)

model.to(DEVICE)
print(f"rho ended at {float(block.rho.detach()):.3f}")

# %%
# Results
# -------
#
# You compare the trained network with three reconstructions of the same
# validation k-space: the adjoint it starts from; conjugate-gradient SENSE,
# which fits the data term alone; and the same ADMM iteration with a wavelet
# penalty in place of the network, run for fifty iterations rather than five.
torch.manual_seed(7)
truth, kspace, adjoint = measure(valid_images)

with torch.no_grad():
    unrolled = model(kspace, A, x0=adjoint)

cg = torch.stack([optim.cg(item, A, maxiter=30) for item in kspace])
wavelet = priors.Wavelet(axes=(-1, -2), weight=0.002)
admm = torch.stack(
    [optim.admm(item, A, wavelet, maxiter=50, rho=0.1) for item in kspace],
)


def quality(estimate):
    """Mean PSNR and SSIM of a batch of magnitudes against the truth."""
    a, b = estimate.abs()[:, None], truth.abs()[:, None]
    return float(psnr(a, b).mean()), float(ssim(a, b).mean())


rows = {
    "adjoint": adjoint,
    "CG SENSE": cg,
    "ADMM, wavelet": admm,
    f"MoDL, K={ITERATIONS}": unrolled,
}
for name, estimate in rows.items():
    made = quality(estimate)
    print(f"{name:>16}   PSNR {made[0]:5.2f} dB   SSIM {made[1]:.3f}")

# sphinx_gallery_start_ignore
reference = truth[0].cpu()
top = float(reference.abs().max())
learned_name = f"MoDL, K={ITERATIONS}"
zoom = (slice(70, 118), slice(40, 88))
compared = ("CG SENSE", "ADMM, wavelet", learned_name)

figure, axes = panels(3, bar=True)
for axis, name in zip(axes[0], compared):
    difference = (scaled(rows[name][0], reference) - reference.abs()).abs() / top
    handle = show(axis, difference, f"{name} error", vmax=0.08, cmap="magma")
figure.colorbar(handle, ax=axes[0], fraction=0.046, label="|error| / peak")
plt.show()

figure, axes = panels(4)
show(axes[0, 0], reference.abs()[zoom], "truth", vmax=top)
for axis, name in zip(axes[0, 1:], compared):
    show(axis, scaled(rows[name][0], reference)[zoom], name, vmax=top)
plt.show()
# sphinx_gallery_end_ignore

# %%
# The error maps share one scale. CG SENSE removes most of the aliasing but
# amplifies the noise, which covers the whole field of view. The wavelet
# penalty and the unrolled network both suppress it, and both leave their
# largest errors at the bright, thin scalp. In the enlarged region the two
# differ little; the network has the higher PSNR, the wavelet penalty the
# slightly higher SSIM. Training also lowered :math:`\rho` from 0.05 to about
# 0.026, which weights the network's output less against the data in each
# x-update than at the start.
#
# Do not read the table as a comparison of methods. Fifteen epochs over 24
# slices of one subject, against a wavelet penalty with a hand-picked weight,
# says nothing about either on measured data. For that you would need many
# subjects, validation on subjects left out of training, and a fixed
# reconstruction time.
#
# Deeper unrolled stack
# ---------------------
#
# Five iterations of a 2D encoding record a computational graph of modest
# size. Ten iterations of a 3D non-Cartesian encoding do not, and the memory
# is dominated by the denoiser. The backward pass of an operator is one more
# application of that operator and stores nothing that grows with the
# iteration count; a convolutional network stores every activation, once per
# iteration.
#
# :class:`~bartorch.learning.Unrolled` provides two alternatives, neither of
# which changes the forward value (:doc:`../../explanations/learned-reconstruction`):
#
# * ``detach=True`` starts each iteration from a detached state, so the graph
#   spans one iteration. With a loss on each image that
#   :meth:`~bartorch.learning.Unrolled.steps` yields, that is greedy
#   per-iteration training, and its memory does not depend on the iteration
#   count.
# * ``checkpoint=True`` keeps only the states between iterations and
#   recomputes the interior of each step during the backward pass. The
#   gradient is the end-to-end one, and each block is applied twice.
#
# Pretraining the denoiser alone, then greedy per-iteration training, then
# end-to-end fine-tuning with checkpointing is the staged schedule reported
# for a fully 3D unrolled reconstruction [#urman]_; the Tour
# :doc:`../09-learning-workflows/02-staged-training` follows it. Greedy
# training does not suit the ADMM step: its image is the x-update, which
# depends on the denoiser only through the previous iteration's auxiliary
# variable, and a detached start cuts that dependence. That Tour uses a
# proximal-gradient step instead, whose image is the denoiser's output.
#
# Compare the gradient of ``rho`` with and without checkpointing. ``rho``
# enters every iteration and every conjugate-gradient solve, so its gradient
# is propagated through all of them:
x, y, start = measure(valid_images[:1])
made = []

for recompute in (False, True):
    stack = learning.Unrolled(
        block,
        iterations=ITERATIONS,
        checkpoint=recompute,
    )
    for parameter in stack.parameters():
        parameter.grad = None
    (stack(y, A, x0=start) - x).abs().square().mean().backward()
    made.append(float(block.rho.grad))

print(f"rho's gradient: {made[0]:.6g} recorded, {made[1]:.6g} recomputed")

# %%
# The two gradients agree to every printed digit: checkpointing changes the
# memory, not the result.
#
# A third alternative is not to unroll. :class:`bartorch.optim.FixedPoint`
# runs the block to its fixed point and differentiates there, by solving the
# adjoint fixed-point equation, so its memory is that of one step whatever
# the iteration count. That is a deep-equilibrium model [#deq]_, and the
# stack you trained is its truncated form.
#
# Exercise: iterations beyond training
# ------------------------------------
#
# The block was trained for five iterations. Wrap the same trained block in
# a new :class:`~bartorch.learning.Unrolled` with fewer or more iterations
# and evaluate it on the validation slices; this needs forward passes only.
depths = (1, 2, 3, 5, 8, 12)
scores = []
with torch.no_grad():
    for depth in depths:
        stack = learning.Unrolled(block, iterations=depth)
        scores.append(quality(stack(kspace, A, x0=adjoint))[0])

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(0.75 * WIDTH, 0.42 * WIDTH))
axis.plot(depths, scores, "o-", lw=1.8, label="MoDL, trained at K=5")
axis.axhline(quality(admm)[0], color="C1", lw=1.2, ls="--", label="ADMM, wavelet")
axis.axvline(ITERATIONS, color="C7", lw=0.8, ls=":")
axis.set_xlabel("iterations at inference")
axis.set_ylabel("PSNR [dB]")
axis.set_xticks(depths)
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# PSNR rises up to the five iterations the block was trained for and falls
# beyond them: at 8 and 12 iterations it is below the wavelet penalty again.
# Training fitted the block to the iterates of a five-step stack and
# constrained nothing after the fifth, so the unrolled network is not a
# convergent iteration. If the iteration count has to be free at inference,
# :class:`~bartorch.optim.FixedPoint` is the formulation that trains for it.
#
# As a spec
# ---------
#
# What this lesson built, stated the way you would ask an agent for it:
#
# .. code-block:: text
#
#    Train a MoDL-style unrolled reconstruction for 2D Cartesian SENSE
#    (128x128, 8 coils, variable-density pattern of 34 of 128 lines including
#    the central 8, known sensitivities, k-space noise 0.005) with bartorch.
#    Wrap deepinv's
#    DnCNN (2 in/out channels, depth 5, untrained) as
#    priors.ImplicitPrior(spatial=2, channels=2), put it in
#    optim.ADMMBlock(rho=0.05, alpha=1.0, cg_maxiter=10) with rho trainable,
#    and unroll 5 iterations with learning.Unrolled. Hold the images in
#    torchio (random flip, rotation up to 8 degrees), simulate k-space in the
#    collate function, and train with lightning (Adam, lr 1e-3, 15 epochs,
#    batch 2, squared error against the fully sampled image, monai PSNR and
#    SSIM on validation). Compare against CG SENSE and wavelet ADMM, and check
#    that checkpoint=True reproduces the gradient of rho.

# %%
#
# References
# ----------
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
#
# .. [#modl] Aggarwal HK, Mani MP, Jacob M. MoDL: model-based deep learning
#    architecture for inverse problems. *IEEE Trans Med Imaging* 38(2):394-405
#    (2019). https://doi.org/10.1109/TMI.2018.2865356
#
# .. [#boyd] Boyd S, Parikh N, Chu E, Peleato B, Eckstein J. Distributed optimization
#    and statistical learning via the alternating direction method of
#    multipliers. *Found Trends Mach Learn* 3(1):1-122 (2011).
#    https://doi.org/10.1561/2200000016
#
# .. [#dncnn] Zhang K, Zuo W, Chen Y, Meng D, Zhang L. Beyond a Gaussian denoiser:
#    residual learning of deep CNN for image denoising. *IEEE Trans Image
#    Process* 26(7):3142-3155 (2017). https://doi.org/10.1109/TIP.2017.2662206
#
# .. [#urman] Urman Y, Nishimura M, Abraham DR, Cao X, Setsompop K. Fully 3D unrolled
#    magnetic resonance fingerprinting reconstruction via staged pretraining and
#    implicit gridding. *Magn Reson Med* 96(5):2516-2529 (2026).
#    https://doi.org/10.1002/mrm.70500
#
# .. [#deq] Bai S, Kolter JZ, Koltun V. Deep equilibrium models. *Advances in Neural
#    Information Processing Systems* 32:688-699 (2019).
#    https://arxiv.org/abs/1909.01377
