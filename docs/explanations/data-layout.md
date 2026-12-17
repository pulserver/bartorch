# Data layout

```{admonition} TL;DR
:class: tldr

- A tensor's axes are BART's dimensions reversed; no copy is made.
- Trajectories are in multiples of $1/\mathrm{FOV}$.
- Centred transforms, unnormalized unless `unitary=True`; affines in RAS millimetres.
```

Before anything is reconstructed, the data have to be in the form bartorch expects: k-space `(coils, z, y, x)` with the readout last, trajectories in grid units, centred FFTs. Every snippet on the following pages uses these conventions.

These conventions apply whenever data enters or leaves bartorch: k-space
read from a scanner file, a trajectory designed in another package, an image
compared against another reconstruction. Two reconstructions of the same data
agree only if they agree on where each axis lies in memory, on the units of the
trajectory, and on the centring and scaling of the Fourier transform.

```{image} ../_static/figures/layout-memory.svg
:class: plot
:alt: Twelve memory cells of a complex64 tensor of shape (2, 2, 3), each labelled with its tensor index (c, y, x) above and its BART index (x, y, c) below; the same offset carries both indices, reversed
```

BART stores an array column-major and gives each dimension a role in
`misc/mri.h`: 0 readout, 1 and 2 phase encoding, 3 coils, 4 sets of maps, 5
echoes, 6 subspace coefficients, 10 time, 13 slices, 15 batch. Reversed, the
readout is the last tensor axis and the coils the fourth from last, so a
command's Cartesian coil k-space is `(coils, z, y, x)`. The operators of
{mod}`bartorch.linop` drop the singleton dimensions a problem does not use:
k-space is `(*batches, coils, *encoding, shots, samples)`. A command keeps
BART's singletons, so a two-dimensional calibration from
{func}`~bartorch.tools.ecalib` is `(coils, 1, y, x)` and several sets of maps
`(sets, coils, 1, y, x)`; {func}`~bartorch.apps.pics` accepts both. Every
layout is listed in {doc}`../developer-guide/internals/data-layout`.

## Trajectory units

A trajectory is in grid units, multiples of $1/\mathrm{FOV}$, so the Nyquist
interval is one. Its last axis holds `(kx, ky, kz)`, `kx` along the last image
axis; a `kz` of zero throughout, or two components, makes the transform
two-dimensional. bartorch provides no conversion function; the rescaling is,
with $N_i$ the matrix size along component $i$:

| Trajectory from | To grid units |
| --- | --- |
| `mri-nufft`, $k \in [-0.5, 0.5)$, component $i$ along image axis $i$ | $k_i N_i$, components reversed |
| `mri-nufft`, $k \in [-\pi, \pi)$ | $k_i N_i / (2\pi)$, components reversed |
| `sigpy`, $k_i \in [-N_i/2, N_i/2]$, last component along the last axis | Same units, components reversed |
| Cycles per metre | $k_i \, \mathrm{FOV}_i$ ({func}`~bartorch.io.read_mrd` with `trajectory_units="1/m"`) |

`torch.flip(k, (-1,))` reverses the components. After this, a transform from
`mri-nufft` agrees with {func}`bartorch.nufft` in sign and phase; its scaling
depends on the backend.

## Fourier transform conventions

| Transform | Centring | Scaling |
| --- | --- | --- |
| {func}`bartorch.fft`, {func}`bartorch.ifft` | Centred unless `uncentred=True` | None in either direction unless `unitary=True` |
| {class}`bartorch.linop.FFT` | Centred unless `centred=False` | Unitary |
| {func}`bartorch.nufft`, {class}`bartorch.linop.NUFFT` | Image centre at index $\lfloor n/2 \rfloor$ | $1/\sqrt{N}$, negative exponent forward |

A centred transform is `fftshift(fftn(ifftshift(x)))` over the transformed
axes, so `bartorch.ifft(bartorch.fft(x, axes), axes)` returns $N x$, where
$N$ is the product of the sizes of the transformed axes; NumPy's pair returns $x$.

## Image geometry

The readers of {mod}`bartorch.io` return, and its writers take, a `(4, 4)`
affine from voxel indices `(x, y, z)`, the last three tensor axes reversed, to
RAS millimetres, as NIfTI and `nibabel` define it. MRD and DICOM state
positions in LPS, and the readers convert them.

With the data in this layout, the next page builds the model that relates them to the image.

:::{note}
- {doc}`../api/io`: the readers and writers.
:::

:::{tip}
- {doc}`../auto_examples/01-basics/01-tensors-and-commands`: the shapes a BART command takes and returns.
- {doc}`../auto_examples/04-non-cartesian/01-trajectories-and-transforms`: trajectories in grid units and the NUFFT.
- {doc}`../auto_examples/08-workflows/03-maps-from-scanner-images`: DICOM and NIfTI images with their affine.
:::
