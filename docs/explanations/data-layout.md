# Data layout

```{admonition} TL;DR
:class: tldr

- A contiguous compatible tensor uses BART dimensions in reverse order.
- Trajectories are in multiples of $1/\mathrm{FOV}$.
- Centred FFT functions are unnormalized by default; image affines use RAS millimetres.
```

Array layout, trajectory units and Fourier-transform conventions define how numerical arrays represent measured k-space and reconstructed images. These conventions must be consistent when exchanging data with other libraries; otherwise identical byte sequences or coordinate values may represent different physical data.

```{image} ../_static/figures/layout-memory.svg
:class: plot
:alt: Twelve memory cells of a complex64 tensor of shape (2, 2, 3), each labelled with its tensor index (c, y, x) above and its BART index (x, y, c) below; the same offset carries both indices, reversed
```

BART stores arrays in column-major order and assigns semantic roles to its dimensions (`misc/mri.h`): 0 readout, 1 and 2 phase encoding, 3 coils, 4 sets of sensitivity maps, 5 echoes, 6 subspace coefficients, 10 time, 13 slices and 15 batch. A contiguous PyTorch tensor uses the reversed shape in row-major order. For example, conventional Cartesian coil k-space has shape `(coils, z, y, x)`, with readout along the last axis. Reinterpreting contiguous compatible memory requires no transposition or data copy; incompatible dtypes or strides can require conversion.

The high-level operators in {mod}`bartorch.linop` omit unused singleton dimensions and distinguish batch and encoding axes. Non-Cartesian k-space thus has shape `(*batches, coils, *encoding, shots, samples)`; see {doc}`../developer-guide/internals/data-layout` for the individual layouts. BART commands retain the spatial singleton axes: for 2D data, {func}`~bartorch.tools.ecalib` returns `(coils, 1, y, x)` for one set of maps and `(sets, coils, 1, y, x)` for multiple sets. {func}`~bartorch.apps.pics` accepts both and reconstructs one image per set.

## Trajectory units

A trajectory is in grid units, multiples of $1/\mathrm{FOV}$, so the Nyquist sampling interval in k-space equals one grid unit. Its last axis holds `(kx, ky, kz)`, `kx` along the last image
axis; two-component coordinates or identically zero `kz` select a two-dimensional transform. Use the conversions below, where $N_i$ denotes the matrix size along component $i$:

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

A centred forward transform is equivalent to `fftshift(fftn(ifftshift(x)))` over the transformed
axes, so `bartorch.ifft(bartorch.fft(x, axes), axes)` returns $N x$, where
$N$ is the product of the sizes of the transformed axes; NumPy's pair returns $x$.

## Image geometry

The {mod}`bartorch.io` readers and writers use a `(4, 4)` affine from voxel indices `(x, y, z)`, the last three tensor axes reversed, to
RAS millimetres, as NIfTI and `nibabel` define it. MRD and DICOM state
positions in LPS, and the readers convert them.

:::{note}
- {doc}`../api/io`: the readers and writers.
:::

:::{tip}
- {doc}`../auto_examples/01-basics/01-tensors-and-commands`: the shapes a BART command takes and returns.
- {doc}`../auto_examples/04-non-cartesian/01-trajectories-and-transforms`: trajectories in grid units and the NUFFT.
- {doc}`../auto_examples/08-workflows/03-maps-from-scanner-images`: DICOM and NIfTI images with their affine.
:::
