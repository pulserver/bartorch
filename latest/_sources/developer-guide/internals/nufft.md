# NUFFT substitution

Numerical settings and implementation of the nonuniform Fourier transform ({doc}`../../explanations/non-cartesian`).

| Component | Source |
| --- | --- |
| CPU and CUDA transform plans | `src/csrc/substitute/finufft.c` |
| BART NUFFT integration | `src/csrc/substitute/nufft_finufft.c` |
| Toeplitz normal kernel | `src/csrc/substitute/psf.c` |
| Python configuration | `src/bartorch/_finufft.py` |
| Numerical tests | `tests/test_finufft.py`, `tests/test_density.py` |

## Tolerance and oversampling

| Setting | Default | Set by |
| --- | --- | --- |
| Tolerance $\varepsilon$ | $10^{-3}$; $10^{-6}$ for `ncalib` and `nlinv` (`_CALIBRATES` in `_dispatch.py`) | `width` of {class}`~bartorch.linop.NUFFT`, BART's `-w`, mapped to the corresponding FINUFFT tolerance |
| Oversampling $\sigma$ | 1.25; 2 for `ncalib` and `nlinv` | `oversampling` of {class}`~bartorch.linop.NUFFT`, BART's `-o` wherever it is not BART's default of 2 |

FINUFFT determines kernel width from the requested tolerance and oversampling factor:

$$
n_s = \left\lceil \frac{\ln(t_f / \varepsilon)}{\pi \sqrt{1 - 1/\sigma}} + 1 \right\rceil,
\qquad t_f = 0.18 \cdot 1.4^{\,d-1},
$$

This relation applies to type-1 and type-2 transforms in $d$ dimensions. bartorch inverts it to convert the requested kernel width into a tolerance, subject to the precision limit of the transform size.  cuFINUFFT accepts $\sigma = 2$ and
$\sigma = 1.25$; other oversampling factors can be planned on the CPU but are not supported on CUDA.

## Adjoint, density compensation and reconstruction

| Estimate | Definition | Property |
| --- | --- | --- |
| Adjoint | $\mathrm{NUFFT}^H y$ | Weights densely sampled regions more heavily; radial sampling density is approximately $1/\lvert k \rvert$. |
| Density-compensated adjoint (gridding reconstruction) | $\mathrm{NUFFT}^H D y$, $d_j \approx 1/\rho(k_j)$ | Compensates for nonuniform sampling density; does not recover unmeasured samples. |
| Reconstruction | Solution of the least-squares or regularized problem with $A$ | Minimizes data discrepancy, optionally regularized; density compensation is not required by the forward model and may instead motivate data weights or initialization |

{func}`~bartorch.estimate_density` iterates $w \leftarrow w / (C * w)$ from
$w = 1$, with $C$ the squared Dirichlet kernel of the grid applied through the
non-uniform transforms.  Weights given to an operator are applied on the
forward pass and conjugated on the adjoint, so $w_j = \sqrt{d_j}$ gives
$W^H W = D$. Weighted least squares then also requires the same $W$ on the measured data.  Sample weights must broadcast to one block of samples.

## Point spread function storage

`nufft.c` is compiled with `nufft_create`, `nufft_create2`, `nufft_get_psf*`,
`nufft_update_*` and `compute_psf*` renamed, so the original names resolve to
the substitution.  The replacement sets BART's `conf.nopsf` flag and computes the PSF with `compute_psf2` using FINUFFT. It retains BART's supported transfer-function storage formats without constructing the PSF using the original gridding implementation.

| BART `--nufft-conf` | Storage of the transfer function |
| --- | --- |
| default, `lowmem`, `no-precomp` | The complete complex array |
| `decomposed-psf` | $2^d$ grids of the image size, one at a time |
| `upper-triag-psf` | Half of the Hermitian kernel matrix of a subspace basis |
| `real-psf` | The real part |
| `compress-psf` | The entries within the trajectory's footprint, and their indices |

For compressed PSFs, the support mask is computed using FINUFFT spreading (`spreadinterponly`) one frequency set at a time, with the same tolerance and oversampling factor as the planned operator. The implementation measures the effective kernel width by spreading a single sample. The Toeplitz normal requires no additional deapodization because the computed PSF already includes this correction.

### CUDA convolution implementations

On CUDA, the standard decomposed implementation transfers the PSF to CPU memory and convolves one frequency set at a time. Pair kernels (`src/csrc/ops/paired.cu`) process two sets simultaneously for cubic grids with a compiled size in `BARTORCH_PAIRED_SIZES`.

The octet kernels (`src/csrc/ops/octet.cu`) instead store a single real-valued scalar transfer function on a padded grid. Each spatial dimension of length $N$ is padded to the smallest compiled length in `BARTORCH_OCTET_SIZES` that is at least $2N-1$. The convolution performs transforms along z and y, then a fused x-direction transform, transfer-function multiplication and inverse transform, followed by inverse transforms along y and z. The entire transfer function remains in GPU memory.

For an encoding without a basis, the scalar PSF is constructed directly from the trajectory using a double-precision cuFINUFFT type-1 transform with squared sample weights $\lvert w_j\rvert^2$ (`bartorch_finufft_spread_double`). Other scalar PSFs can be assembled from the decomposed frequency sets. `toeplitz_for` checks `octet_serves` before allocating these sets, avoiding the redundant construction when the direct path is available.

The most recently computed PSF is cached with a key derived from trajectory coordinates, sample weights, grid dimensions, device and upsampling factor. Encodings that differ only in coil maps can reuse this PSF. Its GPU allocation persists until replacement or `_finufft.drop_octet`; changing the trajectory through `nufft_update_traj` releases the old operator reference. For diagnostics, `_finufft.octet_kernels` controls use of the octet backend for subsequent operators; `_finufft.octets_convolved` and `_finufft.octets_kept` count convolution and cache-reuse operations, respectively.

`_finufft.planned_at(tolerance)` overrides the transform tolerance for operators constructed within the context. Calibration and Toeplitz {class}`~bartorch.linop.ShotSense` in the object-fixed coil frame use this mechanism. On entering the context, the library is initialized before the override is installed.

## Backends

| Path | Backend | Device |
| --- | --- | --- |
| Forward and adjoint transform, point spread function | FINUFFT, compiled into every build | CPU |
| Forward and adjoint transform, point spread function | cuFINUFFT, compiled into the CUDA build | CUDA |
| Transfer-function multiplication | BART with MKL or pocketfft on CPU, cuFFT on CUDA | Either |
| Scalar PSF construction and convolution | Double-precision cuFINUFFT; cuFFTDx octet kernels when built with MathDx | CUDA |
| Unsupported configuration | {class}`~bartorch.BartError` with a diagnostic (e.g. image variation along a trajectory axis in a BART command) | Either |

The tensor device determines the execution backend independently of the trajectory's storage location. Each operator can hold separate CPU and CUDA plans, initialized lazily on the first application to the corresponding device. `_finufft.operators_built()` and `_finufft.normals_built()` count operator constructions by backend. The test suite accesses BART's original gridding implementation through `_finufft.barts_own_gridder()` for numerical comparisons.

## Octet kernels and the accuracy of the normal

When MathDx is available, the octet backend supports scalar PSFs on both cubic and anisotropic grids. The padded-grid PSF is generated in double precision before conversion to the working precision. Recorded tests on grids hundreds of voxels across found an error floor near $10^{-4}$ when the sample positions and PSF computation used single precision, irrespective of the NUFFT tolerance. Double-precision PSF construction reduced the normal-operator discrepancy to a few $10^{-7}$, consistent with the precision of the convolution. These are configuration-specific numerical observations, not universal accuracy guarantees.

For example, the recorded rigid-motion benchmark used a 36 × 440 × 440 volume with 12 coils on an NVIDIA A40. The octet normal took approximately half the time of consecutive transforms and agreed with the double-precision reference within approximately $10^{-6}$; the transform-based normal at default tolerance differed by a few $10^{-3}$. In the same benchmark, the decomposed convolution without the octet kernels took almost three times as long as the transform-based normal. These measurements do not establish a general break-even iteration count.

The normal operator and the evaluation of $A^H y$ must use compatible numerical approximations. A mismatch can be amplified by ill-conditioning during conjugate gradients. In the recorded rigid-motion comparison, an octet normal combined with default-tolerance forward and adjoint transforms produced a solution error more than an order of magnitude larger than the consistently approximated transform pair. Consequently, {class}`~bartorch.linop.ShotSense` uses `TOEPLITZ_TOLERANCE` for the object-fixed forward and adjoint transforms when the octet normal is enabled.
