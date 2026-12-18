# NUFFT substitution

This page documents the numerical settings and implementation of the transforms introduced in {doc}`../../explanations/non-cartesian`. FINUFFT and cuFINUFFT plans are implemented in `src/csrc/substitute/finufft.c`, the replacement BART NUFFT in `nufft_finufft.c`, the normal kernel in `psf.c`, and the Python settings in `src/bartorch/_finufft.py`. See `tests/test_finufft.py` and `tests/test_density.py`.

## Tolerance and oversampling

| Setting | Default | Set by |
| --- | --- | --- |
| Tolerance $\varepsilon$ | $10^{-3}$; $10^{-6}$ for `ncalib` and `nlinv` (`_CALIBRATES` in `_dispatch.py`) | `width` of {class}`~bartorch.linop.NUFFT`, BART's `-w`, converted to the tolerance that gives that width |
| Oversampling $\sigma$ | 1.25; 2 for `ncalib` and `nlinv` | `oversampling` of {class}`~bartorch.linop.NUFFT`, BART's `-o` wherever it is not BART's default of 2 |

FINUFFT has no width parameter.  It sizes its kernel from the tolerance,

$$
n_s = \left\lceil \frac{\ln(t_f / \varepsilon)}{\pi \sqrt{1 - 1/\sigma}} + 1 \right\rceil,
\qquad t_f = 0.18 \cdot 1.4^{\,d-1},
$$

for a type-1 or type-2 transform in $d$ dimensions, so bartorch maps a kernel width to tolerance by inverting this relation, subject to a precision floor for the transform size.  cuFINUFFT accepts $\sigma = 2$ and
$\sigma = 1.25$; any other oversampling plans on the host and fails on a card.

## Adjoint, density compensation and reconstruction

| Estimate | Definition | Property |
| --- | --- | --- |
| Adjoint | $\mathrm{NUFFT}^H y$ | Each sample is added onto the grid; for radial sampling the image is weighted in k-space by the sampling density, approximately $1/\lvert k \rvert$, and blurred |
| Density-compensated adjoint (gridding reconstruction) | $\mathrm{NUFFT}^H D y$, $d_j \approx 1/\rho(k_j)$ | Approximately equalizes the sampling density; unsampled k-space stays missing, and undersampling appears as streaks |
| Reconstruction | Solution of the least-squares or regularized problem with $A$ | Minimizes data discrepancy, optionally regularized; density compensation is not required by the forward model and may instead motivate data weights or initialization |

{func}`~bartorch.estimate_density` iterates $w \leftarrow w / (C * w)$ from
$w = 1$, with $C$ the squared Dirichlet kernel of the grid applied through the
non-uniform transforms.  Weights given to an operator are applied on the
forward pass and conjugated on the adjoint, so $w_j = \sqrt{d_j}$ gives
$W^H W = D$. Weighted least squares then also requires the same $W$ on the measured data.  Weights whose shape does not broadcast onto the samples of one
block are refused.

## Point spread function storage

`nufft.c` is compiled with `nufft_create`, `nufft_create2`, `nufft_get_psf*`,
`nufft_update_*` and `compute_psf*` renamed, so the original names resolve to
the substitution.  The normal operator sets BART's `conf.nopsf`, computes the
function with `compute_psf2` (whose transform is FINUFFT's), and stores it as
BART's operator expects.  Every storage form BART offers is served without a
gridding:

| BART `--nufft-conf` | Storage of the transfer function |
| --- | --- |
| default, `lowmem`, `no-precomp` | The complete complex array |
| `decomposed-psf` | $2^d$ grids of the image size, one at a time |
| `upper-triag-psf` | Half of the Hermitian kernel matrix of a subspace basis |
| `real-psf` | The real part |
| `compress-psf` | The entries within the trajectory's footprint, and their indices |

The mask of a compressed function is found by spreading the trajectory with
FINUFFT's own kernel (`spreadinterponly`), one set of frequencies at a time, at
the tolerance and oversampling the operator was planned with; the width it
spreads with is measured by spreading one sample, not computed from the
formula above.  The Toeplitz normal applies no roll-off: the deapodization is
inside the function FINUFFT computed.

On a card the decomposed function is moved to the host and its sets are
convolved one at a time; the pair kernels (`src/csrc/ops/paired.cu`) take two
at a time on a cubic grid of a size in `BARTORCH_PAIRED_SIZES`.  Where they do
not, the octet kernels (`src/csrc/ops/octet.cu`) take a real scalar function
kept whole on a grid of any shape: each axis is zero-filled to the shortest
length in `BARTORCH_OCTET_SIZES` of at least twice its own less one, and a
coil is transformed along z, then y, then along x with the multiplication by
the function and the transform back in one kernel, then back along y and z.
The function lives on the card at those lengths and nothing is streamed.  It is
made once: where the operator has its trajectory and no basis, by a cuFINUFFT
type 1 transform in double precision from the positions in radians and
$\lvert w_j \rvert^2$ (`bartorch_finufft_spread_double`), otherwise from the
eight sets put back together on the doubled grid.  In the first case BART's
sets are never made: `toeplitz_for` decides before building them that the
octet kernels will serve (`octet_serves`), so the operator costs the function
alone.  The last function made from samples is kept, keyed by a hash of the
positions and strengths, the grid, the device and the upsampling, and an
operator over the same samples takes it over instead of making it again;
encodings over the same poses with other coil sensitivities share one.  The
cache holds a reference of its own, so the function stays on the card after
its operators are freed until another replaces it or `_finufft.drop_octet`
frees it.  A new trajectory (`nufft_update_traj`) lets the old function go.
`_finufft.octet_kernels` turns the kernels off for operators built afterwards,
`_finufft.octets_convolved` counts the coil slabs they convolved and
`_finufft.octets_kept` the functions taken over.

`_finufft.planned_at(tolerance)` plans the transforms of the operators built
inside it at another tolerance, as the calibrating tools and a Toeplitz
{func}`~bartorch.motion.rigid_encoding` do.  The tolerance is read when an
operator is built; the library's first use sets it to bartorch's defaults,
which `planned_at` triggers before setting its own.

## Backends

| Path | Backend | Device |
| --- | --- | --- |
| Forward and adjoint transform, point spread function | FINUFFT, compiled into every build | CPU |
| Forward and adjoint transform, point spread function | cuFINUFFT, compiled into the CUDA build | CUDA |
| Multiplication by the transfer function | BART, with MKL or pocketfft on the host and cuFFT on a card | Either |
| Multiplication by a whole scalar function, and its making | cuFFTDx octet kernels in a build with MathDx; the function by cuFINUFFT in double precision | CUDA |
| A configuration the substitution cannot serve | None: {class}`~bartorch.BartError` naming the reason, for example an image that varies along an axis the trajectory indexes in a BART command | Either |

Which backend serves a transform is decided by where its arguments are, not by
where the trajectory is: BART hands one operator memory on either side, so an
operator holds a pair of plans per side and builds each the first time a
transform is asked for there.  `_finufft.operators_built()` and
`_finufft.normals_built()` count which of FINUFFT and BART built each operator
and normal.  BART's gridder is reachable only through
`_finufft.barts_own_gridder()`, which the tests use for comparison.

## Octet kernels and the accuracy of the normal

On a card, in a build with MathDx, a scalar function kept whole on a grid the
pair kernels do not take, unequal axes included, is convolved whole by the
octet kernels: each axis is zero-filled to the shortest compiled length of at
least twice its own less one, and $h$ is computed there once, in double
precision, from the samples. Computed in single precision, from positions
rounded to floats, a function a few hundred points along an axis comes no
closer to $h$ than $10^{-4}$ however small the tolerance; in double precision
the normal is within a few $10^{-7}$ of the double-precision one, the rounding
of its single-precision convolution. Other functions are convolved one set of
frequencies at a time, or two at a time by the pair kernels on a cubic grid.

A computed normal that uses a different effective transform accuracy may be inconsistent with the forward-adjoint pair used to evaluate a solve's right-hand side $A^H y$. Ill-conditioning can amplify the resulting discrepancy during conjugate gradients: a posed rigid encoding solved through the octet normal
with its transforms at the default tolerance lands more than an order of
magnitude further from the accurate solve than the same solve through the
transforms' own normal. {func}`~bartorch.motion.rigid_encoding` therefore plans
its transforms at `TOEPLITZ_TOLERANCE` when the octet kernels apply its normal.
