r"""
======================
Annealed plug-and-play
======================

Train a noise-conditioned image denoiser and use it in
plug-and-play ADMM reconstruction [#pnp]_. Compare fixed
denoising strengths with a schedule that decreases the strength
over iterations, and apply the same denoiser to a different
undersampling pattern without retraining.

A proximal step for a regularizer :math:`\lambda\phi(x)` has
a Gaussian maximum-a-posteriori interpretation with noise variance
:math:`\sigma^2=\lambda/\rho` if :math:`\phi` is a negative
log-prior. This motivates the schedule
:math:`\rho_k=\lambda/\sigma_k^2` [#dpir]_. An arbitrary learned
denoiser need not be the proximal map of any regularizer; the
resulting plug-and-play iteration does not in general minimize
that explicit objective.

**Learning objectives**

- Train a noise-conditioned denoiser and integrate it into plug-and-play
  ADMM.
- Compare fixed and decreasing denoising strengths and evaluate a different
  sampling pattern.

**Prerequisites:** lesson 10, :doc:`../06-learning/01-plug-and-play`,
and lesson 11, :doc:`../06-learning/02-modl-with-admm`.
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
# Train on BrainWeb [#brainweb]_ subject 0 and evaluate reconstructions
# of subject 4 using eight simulated coils. Use the Cartesian
# acquisition generator to vary acceleration in the later comparison.
# Each subject uses its own dataset's tissue-label map and T1/T2 values.
# Relative proton densities for BrainWeb v2 are illustrative assignments,
# since its tissue table does not supply PD. The signal is the
# membership-weighted sum of the tissue-specific spin-echo signals.
import lightning
import torch

import bartorch
import bartorch.tools as bt

from bartorch import learning, linop, optim, priors
from monai.metrics import PSNRMetric
from torch.utils.data import DataLoader

COILS = 8
ITERATIONS = 12
NOISE = 0.02

_ = torch.manual_seed(0)

train_images = brain_slices(subject=0, count=24)
valid_images = brain_slices(subject=4, count=8)

coils = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
sensitivities = coils / bartorch.rss(coils, axes=(0,), keepdim=True)


def acquisition(acceleration, seed):
    """Cartesian SENSE, one line in ``acceleration`` on average."""
    ky = torch.arange(SIZE) - SIZE / 2
    density = torch.exp(-0.5 * (ky / (SIZE / 6)) ** 2)
    chance = density / density.sum() * (SIZE / acceleration)
    draw = torch.rand(SIZE, generator=torch.Generator().manual_seed(seed))
    lines = draw < chance
    lines[SIZE // 2 - 4 : SIZE // 2 + 4] = True
    pattern = lines.to(torch.complex64)[:, None].expand(SIZE, SIZE)
    pattern = pattern.contiguous()
    return linop.CartesianSense(sensitivities, (SIZE, SIZE), pattern=pattern), pattern


def measure(A, pattern, generator):
    made = []
    for x in valid_images:
        shape, kind = A.oshape, torch.complex64
        noise = torch.randn(shape, dtype=kind, generator=generator)
        made.append(A(x) + NOISE * noise * pattern)
    return made


A, pattern = acquisition(4, seed=1)
kspace = measure(A, pattern, torch.Generator().manual_seed(3))

# %%
# Noise-conditioned denoiser
# --------------------------
#
# With ``noise=True``, the U-Net conditions feature modulation
# on the noise level. Train on complex image pairs corrupted by
# complex white Gaussian noise, with a standard deviation drawn
# log-uniformly between 0.005 and 0.2 in the normalization of the
# example images. :class:`~bartorch.learning.ComplexNet` normalizes
# the input peak magnitude around the network. The conditioning
# parameter is interpreted relative to this scaling. No encoding
# operator is needed to generate the training pairs.
LOW, HIGH = 0.005, 0.2

network = learning.UNet(2, spatial=2, widths=(16, 32, 64), noise=True)
denoiser = learning.ComplexNet(network, spatial=2)


def pairs(images):
    made = []
    for x in images:
        sigma = LOW * (HIGH / LOW) ** torch.rand(())
        noisy = x + sigma * torch.randn_like(x)
        made.append({"input": noisy, "target": x, "sigma": sigma.reshape(1)})
    return made


trainer = lightning.Trainer(
    max_epochs=30,
    accelerator="cpu",
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    enable_progress_bar=False,
)
trainer.fit(
    learning.Reconstruction(denoiser, "denoiser", lr=2e-3),
    DataLoader(train_images, batch_size=4, shuffle=True, collate_fn=pairs),
    DataLoader(valid_images, batch_size=4, collate_fn=pairs),
)

# %%
# Evaluate standalone denoising at three noise levels using mean
# magnitude PSNR over the eight validation slices.
psnr = PSNRMetric(max_val=1.0)
truth = torch.stack(valid_images).abs()[:, None]


def score(images):
    return float(psnr(images.abs()[:, None], truth).mean())


with torch.no_grad():
    for sigma in (0.01, 0.05, 0.1):
        noisy = torch.stack(valid_images)
        noisy = noisy + sigma * torch.randn_like(noisy)
        level = torch.tensor([sigma])
        denoised = torch.stack([denoiser(x[None], level)[0] for x in noisy])
        before, after = score(noisy), score(denoised)
        print(f"sigma {sigma}: {before:5.2f} dB noisy, {after:5.2f} denoised")

# %%
# Annealing schedules
# -------------------
#
# :class:`~bartorch.priors.ImplicitPrior` and
# :class:`~bartorch.optim.ADMMBlock` accept schedules of denoiser
# noise levels and ADMM penalty parameters respectively. Their
# last values are reused if iterations exceed the schedule length.
# Decrease :math:`\sigma_k` geometrically from 0.1 to 0.01 over
# twelve iterations and set :math:`\rho_k=\lambda/\sigma_k^2`.
# The ADMM block rescales the dual variable on each penalty change
# to preserve the unscaled multiplier. Compare with fixed noise
# levels of 0.03 and 0.01 at the same :math:`\lambda`.
LAMBDA = 1e-4

schedules = {
    "annealed, 0.1 to 0.01": torch.logspace(-1.0, -2.0, ITERATIONS),
    "fixed, 0.03": torch.full((ITERATIONS,), 0.03),
    "fixed, 0.01": torch.full((ITERATIONS,), 0.01),
}


def plug_and_play(sigma, lam=LAMBDA):
    prior = priors.ImplicitPrior(denoiser, sigma=sigma.tolist())
    rho = (lam / sigma**2).tolist()
    block = optim.ADMMBlock(prior, rho=rho, cg_maxiter=5)
    return learning.Unrolled(block, iterations=ITERATIONS)


# %%
# Use :meth:`~bartorch.learning.Unrolled.steps` to calculate
# image quality for each iterate.
curves, results = {}, {}
with torch.no_grad():
    for name, sigma in schedules.items():
        runs = [list(plug_and_play(sigma).steps(y, A)) for y in kspace]
        iterates = [torch.stack(images) for images in zip(*runs)]
        curves[name] = [score(images) for images in iterates]
        results[name] = iterates[-1]
cg = torch.stack([optim.cg(y, A, maxiter=20) for y in kspace])
results["CG SENSE, 20 iterations"] = cg

# sphinx_gallery_start_ignore
for name, images in results.items():
    print(f"{name:>24}   PSNR {score(images):5.2f} dB")

figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.2))
for name, curve in curves.items():
    axis.plot(range(1, ITERATIONS + 1), curve, marker="o", label=name)
axis.axhline(score(results["CG SENSE, 20 iterations"]), color="0.55", ls="--", label="CG-SENSE")
axis.set_xlabel("iteration")
axis.set_ylabel("PSNR (dB)")
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# Large denoising levels can suppress aliasing and noise at the
# expense of smoothing; smaller levels can preserve detail but
# with the selected penalty may require more iterations.
# Compare the PSNR curves and error maps over the finite iteration
# budget. These curves quantify reference-image fidelity, not
# proof of convergence.

# sphinx_gallery_start_ignore
compare(
    valid_images[5],
    {
        "CG-SENSE": results["CG SENSE, 20 iterations"][5],
        "annealed plug-and-play": results["annealed, 0.1 to 0.01"][5],
    },
    crop=(slice(22, 58), slice(30, 66)),
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# Transfer to a different acquisition
# -----------------------------------
#
# Repeat reconstruction at nominal acceleration 6 with the
# same image-trained denoiser and annealing schedule. Acquisition
# independence of the training loss makes this technically possible,
# but reconstruction quality depends on the new encoding and
# how its iterates relate to the training distribution.
A6, pattern6 = acquisition(6, seed=2)
kspace6 = measure(A6, pattern6, torch.Generator().manual_seed(4))
annealed_pnp = plug_and_play(schedules["annealed, 0.1 to 0.01"])
with torch.no_grad():
    annealed = torch.stack([annealed_pnp(y, A6) for y in kspace6])
cg6 = torch.stack([optim.cg(y, A6, maxiter=20) for y in kspace6])
print(f"R = 6: annealed plug-and-play {score(annealed):5.2f} dB")
print(f"R = 6: CG SENSE {score(cg6):5.2f} dB")

# sphinx_gallery_start_ignore
compare(
    valid_images[5],
    {"CG-SENSE, R = 6": cg6[5], "annealed, R = 6": annealed[5]},
    crop=(slice(22, 58), slice(30, 66)),
)
plt.show()
# sphinx_gallery_end_ignore

# %%
# At higher acceleration the encoding is less well determined.
# Compare residual artifacts and PSNR of CG-SENSE and plug-and-play
# for this sampling realization.
#
# Effect of the penalty schedule
# ------------------------------
#
# Vary :math:`\lambda` by a factor of ten in each direction while
# holding the denoiser and noise schedule fixed; this scales the
# penalties in all data-consistency updates.
for lam in (LAMBDA / 10, LAMBDA, LAMBDA * 10):
    pnp = plug_and_play(schedules["annealed, 0.1 to 0.01"], lam=lam)
    with torch.no_grad():
        made = torch.stack([pnp(y, A) for y in kspace])
    print(f"lambda {lam:.0e}: PSNR {score(made):5.2f} dB")

# %%
# Smaller :math:`\lambda` lowers every :math:`\rho_k` and hence
# the influence of the auxiliary-variable estimate on the
# data-consistency step. Larger values increase that influence.
# The measured PSNR depends on the resulting trajectory of the
# plug-and-play iteration and cannot be inferred solely from
# the denoising strengths.

# %%
#
# References
# ----------
#
# .. [#pnp] Venkatakrishnan SV, Bouman CA, Wohlberg B. Plug-and-play priors for
#    model based reconstruction. *IEEE Global Conference on Signal and
#    Information Processing* 945-948 (2013).
#    https://doi.org/10.1109/GlobalSIP.2013.6737048
#
# .. [#dpir] Zhang K, Li Y, Zuo W, Zhang L, Van Gool L, Timofte R. Plug-and-play
#    image restoration with deep denoiser prior. *IEEE Trans Pattern Anal Mach
#    Intell* 44(10):6360-6376 (2022). https://doi.org/10.1109/TPAMI.2021.3088914
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
