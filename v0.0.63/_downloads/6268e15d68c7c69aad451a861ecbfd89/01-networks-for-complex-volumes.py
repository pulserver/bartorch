r"""
============================
Networks for complex volumes
============================

Train a 3D denoising network for multi-contrast complex MR volumes.
Evaluate the trained network on a different simulated subject using
whole-volume and patchwise inference. Compare the magnitude and spatial
distribution of residual errors at patch boundaries.

Complex contrasts are represented as separate real and imaginary channels.
The shared spatial anatomy across contrasts can provide a useful
denoising constraint, while normalization balances their differing
signal scales.

**Learning objectives**

- Represent complex multi-contrast volumes as real and imaginary channels.
- Compare whole-volume and patchwise inference on a held-out subject.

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


def show(axis, values, title=None, vmax=None, cmap="gray", *, origin="upper"):
    """One panel, of a magnitude."""
    values = values.detach().abs().cpu().numpy() if hasattr(values, "detach") else values
    handle = axis.imshow(values, cmap=cmap, vmin=0.0, vmax=vmax, origin=origin)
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

    The whole images and the magnified regions are the two rows of one figure.
    A second figure holds the magnitude error of each result relative to the
    peak of the reference, on one window ``scale`` shared by all of them (by
    default the 99th percentile of the largest error), and the NRMSE.
    """
    top = float(truth.abs().max())
    names = ["reference", *results]
    images = [truth, *results.values()]
    figure, axes = panels(2, len(images))
    for axis, name, image in zip(axes[0], names, images):
        show(axis, image, name, vmax=top)
    outline(axes[0, 0], crop)
    for axis, image in zip(axes[1], images):
        show(axis, image[crop], vmax=top)
    axes[1, 0].set_ylabel("enlarged")

    difference = [(made.abs() - truth.abs()).abs() / top for made in results.values()]
    if scale is None:
        scale = max(float(torch.quantile(d.flatten(), 0.99)) for d in difference)
    figure, axes = panels(1, len(results), bar=True)
    for axis, name, made, error in zip(axes[0], results, results.values(), difference):
        handle = show(
            axis, error, f"{name}\nNRMSE {nrmse(made, truth):.3f}", vmax=scale, cmap="magma"
        )
    figure.colorbar(handle, ax=axes[0], fraction=0.046, label="|error| / peak")


# The phantom: three spin-echo contrasts of a BrainWeb [#brainweb]_ subject,
# each voxel the sum of the signals of the tissues it contains, with a smooth
# background phase per contrast.
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
SIZE = 64
CONTRASTS = {"T1w": (600.0, 12.0), "T2w": (4000.0, 100.0), "PDw": (4000.0, 12.0)}  # TR, TE in ms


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


axis = torch.linspace(-1.0, 1.0, SIZE)
grid_z, grid_y, grid_x = torch.meshgrid(axis, axis, axis, indexing="ij")


def brain_volume(subject):
    """Three complex spin-echo contrasts of a BrainWeb subject, ``(3, SIZE, SIZE, SIZE)``."""
    volume, tissue = phantom_tissues(subject)
    occupied = np.nonzero(volume.sum(-1) > 0.5)
    middle = [int((a.min() + a.max()) / 2) for a in occupied]
    half = int(round(1.1 * max(a.max() - a.min() for a in occupied) / 2))
    box = np.zeros((2 * half,) * 3 + volume.shape[-1:], dtype=np.float32)
    source = tuple(slice(max(0, c - half), min(n, c + half)) for c, n in zip(middle, volume.shape))
    box[tuple(slice(s.start - (c - half), s.stop - (c - half)) for s, c in zip(source, middle))] = (
        volume[source]
    )
    memberships = torch.nn.functional.interpolate(
        torch.as_tensor(box).permute(3, 0, 1, 2)[None], size=(SIZE,) * 3, mode="area"
    )[0].flip(1)
    made = []
    for index, (tr, te) in enumerate(CONTRASTS.values()):
        signal = tissue["PD"] * (1 - np.exp(-tr / tissue["T1"])) * np.exp(-te / tissue["T2"])
        image = (memberships * torch.as_tensor(signal)[:, None, None, None]).sum(0)
        phase = torch.exp(1j * (0.8 * grid_x**2 - 0.4 * grid_y * grid_z + 0.5 * index * grid_z))
        made.append(image / image.max() * phase)
    return torch.stack(made).to(torch.complex64)


# sphinx_gallery_end_ignore

# %%
# Multi-contrast volume
# ---------------------
#
# Generate T1-weighted (TR 600 ms, TE 12 ms), T2-weighted
# (TR 4000 ms, TE 100 ms) and proton-density-weighted (TR 4000 ms,
# TE 12 ms) spin-echo contrasts using BrainWeb [#brainweb]_, each with
# a simulated smooth phase. The input volume has shape
# ``(3, z, y, x)`` on a 64 x 64 x 64 grid. Train on subject 0 and
# evaluate on subject 4 after adding complex Gaussian noise.
# Each subject uses its own dataset's tissue-label map and T1/T2 values.
# Relative proton densities for BrainWeb v2 are illustrative assignments,
# since its tissue table does not supply PD. The signal is the
# membership-weighted sum of the tissue-specific spin-echo signals.
import lightning
import torch
import torchio as tio

from bartorch import learning
from torch.utils.data import DataLoader

PATCH = 32
NOISE = 0.06

_ = torch.manual_seed(0)

train_volume = brain_volume(subject=0)
test_volume = brain_volume(subject=4)
noisy = test_volume + NOISE * torch.randn_like(test_volume)
print(f"test volume {tuple(test_volume.shape)}, {test_volume.dtype}")

# sphinx_gallery_start_ignore
figure, axes = panels(2, 3)
for column, name in enumerate(CONTRASTS):
    show(axes[0, column], test_volume[column, SIZE // 2], name, origin="lower")
    show(axes[1, column], noisy[column, SIZE // 2], f"{name}, noisy", origin="lower")
plt.show()
# sphinx_gallery_end_ignore

# %%
# Complex-valued network
# ----------------------
#
# The residual :class:`~bartorch.learning.UNet` initializes its last
# convolution to zero, so the untrained model represents the identity.
# :class:`~bartorch.learning.ComplexNet` converts three complex
# contrasts into six real channels (real parts followed by imaginary
# parts), and restores the complex representation after the network.
# With ``normalize="whiten"``, per-item channel means and covariance
# are used for decorrelation and variance normalization, with
# eigenvalue regularization for nearly singular covariance matrices.
# The inverse transformation is applied to the network's output.
net = learning.UNet(6, spatial=3, widths=(8, 16, 32))
denoiser = learning.ComplexNet(net, spatial=3, channels=1, normalize="whiten")
weights = sum(p.numel() for p in net.parameters())
print(f"{weights} weights, {4 * weights / 1e6:.2f} MB in single precision")

with torch.no_grad():
    identity = torch.allclose(denoiser(noisy[None])[0], noisy, atol=1e-5)
print("untrained network returns its input:", identity)

# %%
# Patch sampling and augmentation
# -------------------------------
#
# Store real-valued channels in a :class:`torchio.ScalarImage` and
# sample 32 x 32 x 32 patches. Spatial flips and a common random
# complex gain (:class:`~bartorch.learning.RandomGain`) preserve
# the representation of complex signal. Avoid unrelated nonlinear
# intensity transformations of the real and imaginary components,
# which change the phase and magnitude inconsistently. This training
# uses a restricted phase range; equivariance to arbitrary complex
# phase rotations is not built into the U-Net.
volume = learning.as_real(train_volume).flatten(0, 1)
subject = tio.Subject(image=tio.ScalarImage(tensor=volume))
augment = tio.Compose(
    [
        tio.RandomFlip(axes=(0, 1, 2)),
        learning.RandomGain(phase=0.3, log_scale=0.2),
    ]
)
queue = tio.Queue(
    tio.SubjectsDataset([subject], transform=augment),
    max_length=64,
    samples_per_volume=32,
    sampler=tio.UniformSampler(PATCH),
    num_workers=0,
)

# %%
# Generate training pairs by adding random complex Gaussian noise to
# the patches. Subject 4 supplies validation data; its evaluation
# illustrates out-of-training-subject performance for this example,
# not performance on an independent clinical cohort.


def pairs(patches):
    made = []
    for patch in patches:
        real = patch["image"][tio.DATA].unflatten(0, (2, 3))
        clean = learning.as_complex(real)
        noisy_patch = clean + NOISE * torch.randn_like(clean)
        made.append({"input": noisy_patch, "target": clean})
    return made


validation = [{"input": noisy, "target": test_volume}]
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
    DataLoader(queue, batch_size=4, collate_fn=pairs),
    DataLoader(validation, batch_size=1, collate_fn=list),
)

# %%
# Patchwise inference
# -------------------
#
# :class:`~bartorch.learning.Patchwise` transfers batches of
# patches from the host to the network device and assembles the
# results back on the host. This limits device activation memory
# to patches rather than the whole volume, and can overlap transfers
# and computation at inference. The whole-volume inference fits in
# memory for this example and provides a numerical reference.
#
# Padding at patch boundaries changes the network receptive field
# relative to whole-volume inference. Random grid shifts
# (``shift=True``) distribute boundary errors over different
# locations between calls. Use :func:`~bartorch.learning.moments`
# to average the shifted predictions and quantify their variability.
grid = (PATCH,) * 3
whole_net = learning.ComplexNet(net, spatial=3, channels=1, normalize="whiten")
fixed = learning.ComplexNet(
    learning.Patchwise(net, grid, shift=False),
    spatial=3,
    channels=1,
    normalize="whiten",
)
shifted = learning.ComplexNet(
    learning.Patchwise(net, grid, shift=True),
    spatial=3,
    channels=1,
    normalize="whiten",
)

with torch.no_grad():
    whole = whole_net(noisy[None])[0]
    on_grid = fixed(noisy[None])[0]
    averaged, spread = learning.moments(
        lambda: shifted(noisy[None])[0],
        samples=8,
    )

# sphinx_gallery_start_ignore


def error(made):
    return float((made - test_volume).norm() / test_volume.norm())


print(f"noisy                  relative error {error(noisy):.4f}")
for name, made in (("whole volume", whole), ("fixed grid", on_grid), ("8 random grids", averaged)):
    print(
        f"{name:<22} relative error {error(made):.4f}, "
        f"departure from the whole volume {float((made - whole).norm() / whole.norm()):.4f}"
    )

cut = (1, slice(None), slice(None), SIZE // 2 + 3)  # the T2w contrast, a sagittal slice
compare(
    test_volume[cut],
    {"noisy": noisy[cut], "denoised, whole": whole[cut]},
    crop=(slice(14, 46), slice(16, 48)),
)
plt.show()

figure, axes = panels(1, 2, bar=True)
top = float(test_volume[cut].abs().max())
departure_grid = (on_grid - whole)[cut].abs() / top
departure_avg = (averaged - whole)[cut].abs() / top
scale = float(departure_grid.max())
show(axes[0, 0], departure_grid, "fixed grid − whole", vmax=scale, cmap="magma")
handle = show(axes[0, 1], departure_avg, "8 random grids − whole", vmax=scale, cmap="magma")
figure.colorbar(handle, ax=axes[0], fraction=0.046, label="|departure| / peak")
plt.show()
# sphinx_gallery_end_ignore

# %%
# The figures compare denoising on subject 4 and its spatial
# difference from the whole-volume prediction. A fixed grid produces
# planar boundary artifacts. Averaging over shifted grids distributes
# these errors spatially without necessarily reducing their overall
# norm. The variance from :func:`~bartorch.learning.moments`
# measures dependence on the patch grid, not reconstruction accuracy
# (see :doc:`05-uncertainty`).
#
# Spatial and temporal networks
# -----------------------------
#
# The parameter count and activation shapes determine the memory
# requirements. For dynamic data, use ``frames=True`` to apply
# spatial and one-dimensional temporal convolutions separately and
# avoid downsampling the temporal axis. ``periodic=True`` uses
# circular temporal padding, appropriate only when the data are
# periodic (for example one complete cardiac cycle).
candidates = {
    "3D, widths (8, 16, 32)": net,
    "3D, default widths": learning.UNet(6, spatial=3),
    "3D + frames, default widths": learning.UNet(
        6,
        spatial=3,
        frames=True,
        periodic=True,
    ),
}

# sphinx_gallery_start_ignore
for name, candidate in candidates.items():
    count = sum(p.numel() for p in candidate.parameters())
    print(f"{name:<28} {count / 1e6:5.2f} M weights, {2 * count / 1e6:5.1f} MB in half precision")
# sphinx_gallery_end_ignore

# %%
# Frame-resolved input has shape
# ``(batch, channels, frames, z, y, x)``.
frames = torch.randn(1, 6, 10, 16, 16, 16)
cine = learning.UNet(6, spatial=3, widths=(8, 16), frames=True, periodic=True)
print("(n, channels, frames, z, y, x):", tuple(cine(frames).shape))

# %%
# Sensitivity to patch grids
# --------------------------
#
# Evaluate the departure from the whole-volume prediction when
# averaging 2, 4, 8 and 16 calls with shifted grids. This tests
# inference variability without retraining.
counts = (2, 4, 8, 16)
departures = []
with torch.no_grad():
    for count in counts:
        mean, _ = learning.moments(
            lambda: shifted(noisy[None])[0],
            samples=count,
        )
        departures.append(float((mean - whole).norm() / whole.norm()))

# sphinx_gallery_start_ignore
figure, axis = plt.subplots(figsize=(0.75 * PAGE_WIDTH, 0.42 * PAGE_WIDTH))
axis.plot(counts, departures, "o-", lw=1.8, label="random grids, averaged")
fixed_departure = float((on_grid - whole).norm() / whole.norm())
axis.axhline(fixed_departure, color="C1", ls="--", label="one fixed grid")
axis.set_xscale("log", base=2)
axis.set_xticks(counts, [str(c) for c in counts])
axis.set_xlabel("shifted calls averaged")
axis.set_ylabel("departure from whole volume")
axis.set_ylim(0, None)
axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
plt.show()
# sphinx_gallery_end_ignore

# %%
# More shifted calls reduce the Monte Carlo variability of their
# average, but cannot eliminate its systematic difference from the
# whole-volume result. Inspect the distribution of seam artifacts
# and the overall error separately.

# %%
#
# References
# ----------
#
# .. [#brainweb] Collins DL, Zijdenbos AP, Kollokian V, Sled JG, Kabani NJ, Holmes CJ,
#    Evans AC. Design and construction of a realistic digital brain phantom.
#    *IEEE Trans Med Imaging* 17(3):463-468 (1998).
#    https://doi.org/10.1109/42.712135
