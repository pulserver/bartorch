# Encoding form and lowering

This page specifies the planner, encoding executor, normal operator and distinction between encoding and batch axes for the model introduced in {doc}`../../explanations/encoding`. The form and plan are defined in `src/bartorch/linop/_form.py`; matching and lowering are in `src/bartorch/linop/_plan.py`, execution in `src/csrc/ops/sense.c`. Tests are in `tests/test_plan.py`, `tests/test_sense.py` and `tests/test_linop_mri.py`.

## Sensitivity encoding

A receive coil measures the transverse magnetization weighted by its
sensitivity and integrated against the phase of the gradients.  With $x(r)$
the object, $S_c(r)$ the sensitivity of coil $c$ and $k_j$ the k-space position
of sample $j$,

$$
y_{c,j} = \int S_c(r)\, x(r)\, e^{-2\pi i\, k_j \cdot r}\, \mathrm{d}r ,
$$

which on a voxel grid is $A = PFS$: $S$ maps the image to one coil image per
channel, $F$ is the Fourier transform of each, and $P$ selects the acquired
samples.  Undersampling a phase-encoding direction by $R$ folds $R$ voxels
$\mathrm{FOV}/R$ apart onto each other; with $C \ge R$ coils whose
sensitivities at those voxels are linearly independent the fold is
invertible, and the SNR of the unfolded image is that of the fully sampled one
divided by $g\sqrt{R}$, where the g-factor $g \ge 1$ depends on the coil
geometry voxel by voxel.  {func}`~bartorch.tools.ecalib` estimates the
sensitivities by ESPIRiT from the ACS region, {func}`~bartorch.tools.nlinv`
jointly with the image, and {func}`~bartorch.tools.ncalib` from non-Cartesian
samples.

## Factors of the form

| Symbol | Name | Instances |
| --- | --- | --- |
| $I$ | Image-side factor | Coil sensitivities; spatial weights of the terms of a contraction, such as the field-map phase of a time segment |
| $T$ | Transform | FFT on the image grid; NUFFT along a trajectory; wave encoding, an FFT with a point spread function between the readout and phase-encode transforms |
| $O$ | K-space-side factor | Sampling pattern or table of sampled phase encodes; density weights; subspace basis; sample weights of the terms of a contraction; a slice phase |
| $\sum_a$ | Contraction | Subspace coefficients; time segments; shots; slices of a simultaneous multislice acquisition |

## Lowering

Composition with `@` and `+` constructs a deferred `_Composition` description and infers shapes from its operands. On first use of the native handle (application, adjoint, solve or plan inspection), `_plan.describe` and `_plan.lower` analyse the complete description.

- A product of {class}`~bartorch.linop.Diagonal` operators around one encoding
  is a `Chain`; a sum of chains is a `Sum`.
- A sum of chains that share an encoding is lowered to a contraction (`contraction="segments"`). Terms with distinct encodings remain separate operators.
- For non-Cartesian trajectories, contractions with sample-dependent k-space weights use subspace encoding (`contraction="subspace"`). The normal operator has one kernel per pair of coefficients.
- Selecting individual sensitivity-map sets and assigning each a k-space phase produces a slice contraction (`contraction="slices"`). The executor transforms the coil images for each slice separately and sums the slices after application of their k-space factors.
- Image weights that differ across sensitivity-map sets are applied before summing the sets in the coil loop.
- Coil-dependent factors prevent coil batching of a sum of chains. The planner uses BART's operator composition instead (`contraction="chained"`).
- Non-diagonal operations outside a supported transform remain separate operators. When such an operation surrounds a lowered MRI encoding, the reported plan describes the encoding.

## Plan fields

`A.plan` reports the execution plan returned by the library after operator construction.

| Field | Reports |
| --- | --- |
| `transform` | `"fft"`, `"nufft"`, `"wave"` or `"none"` |
| `image`, `kspace` | The element-wise factors on each side of the transform |
| `contraction`, `terms` | `"subspace"`, `"segments"`, `"slices"`, `"chained"` or `None`, and the number of terms |
| `normal` | `"kernel"`, `"transform"` or `"applications"` |
| `coil_batch`, `streamed` | Coils per slab (0 for all coils in a BART operator chain), and the streamed dimension |
| `executor` | `"slab"` where the executor took the form, `"chain"` where BART's chain of operators runs instead |
| `fused` | `executor == "slab"` and `contraction != "chained"` |
| `cartesian` | Trajectory axes transformed by FFT because they lie on the image grid; the NUFFT handles remaining axes: `("z",)` for a stack of stars |
| `items` | Items along encoding axes the trajectory varies along and the image varies along too, each with its own transform and normal kernel |
| `centring` | For an FFT, `"folded"` where the coil loop applies the centring outside the transform (see below), `"transform"` where the centred transform applies it, `"maps"` for BART's modulated convention; `None` for the other transforms |

## Normal operator

`plan.normal` is one of three.

- **`"kernel"`, on a grid.**  With a pattern $P$,
  $A^H A = \sum_c \overline{S_c} F^H P F S_c$.  With a subspace basis $\Phi$
  the pattern becomes a kernel over pairs of coefficients,
  $K_{aa'}(k) = \sum_t \overline{\Phi_{at}}\, \Phi_{a't}\, P_t(k)$, computed
  once at build time, so the cost does not grow with the frames.  A wave
  pattern that varies along the readout has no such kernel, because the wave
  point spread function sits between the readout and phase-encode transforms.
- **`"kernel"`, along a trajectory.**  The transform's normal
  $Q = \mathrm{NUFFT}^H W^H W\, \mathrm{NUFFT}$ is a convolution with a point
  spread function ({doc}`nufft`).  The full normal
  $\sum_c \overline{S_c}\, Q\, S_c$ is not translation invariant and is applied
  coil by coil.  With a subspace basis the kernel of $Q$ is taken over pairs of
  coefficients.
- **`"transform"`** where there is no k-space factor and the transform's own
  normal is the whole of it, and **`"applications"`** -- the forward followed
  by the adjoint -- for a Cartesian or wave contraction over segments or
  slices, for a wave pattern along the readout, and with `toeplitz=False`.

## Centring

Let $F$ denote the uncentred FFT, $M$ the diagonal modulation applied by {func}`bartorch.fftmod`, and $s = 1/\sqrt{N}$ the unitary normalization for $N$ transformed voxels. BART's centred unitary transform is $sMFM$. The modulation commutes with the image-domain coil sensitivities and the k-space-domain basis and sampling pattern.

For even-length transformed dimensions with only a sampling pattern and basis surrounding the transform, the executor applies $M$ to the input image once before processing coil batches. The adjoint applies $\overline M$ after accumulating the coil contributions. The k-space factor incorporates $sMP$. Each coil batch therefore requires an out-of-place uncentred FFT and a multiplication, avoiding two separate modulation passes and a copy per batch. This path is implemented by `bartorch_grid_fold` in `grid.c` and reported as `plan.centring == "folded"`.

For odd-length axes, the executor uses the centred FFT directly. This optimization does not apply to the normal operator; CUDA normal callbacks incorporate the centring modulation into their memory reads and writes.

## Encoding and batch axes

| Axis | Definition | Examples | Cost |
| --- | --- | --- | --- |
| Encoding axis | Indexed by the trajectory or the sampling pattern | Frames, echoes, cardiac phases | Joins the samples of one transform when the image does not vary along it; one transform per item, under the one coil loop, when it does (`plan.items`) |
| Batch axis | Not indexed by the trajectory; items share it and are encoded independently | Slices with their own sensitivities, averages, repetitions | One transform plan for all items |

Where a basis contracts an encoding axis, the image carries coefficients and
every sample the trajectory indexes belongs to one point set.  Batch-dependent sensitivities have shape `(batch, 1, coils, y, x)`, a batch axis in
front of a sets axis, and are included in the operator dimensions rather than processed as separate blocks.
Under BART's own commands, the NUFFT substitution refuses an image that varies
along a trajectory axis, with the reason.


## Shot-resolved rigid motion

Consider segmented 3D Cartesian data in which each shot $s$ acquires a disjoint set of phase-encoding lines. Let $M_s$ be the corresponding sampling mask, $R_s$ the rotation about the image-grid centre and $d_s$ the translation. Two models are implemented in {doc}`../../api/motion`.

### Object-fixed sensitivity maps

{class}`~bartorch.linop.ShotSense` with `coil_frame="object"` assumes that the coil sensitivity map $S_c$ and object $x$ undergo the same rigid transformation. If $k$ denotes the k-space coordinate in scanner coordinates, the predicted sample in coil $c$ is

$$
y_{c,s}(k) = e^{-2\pi i k \cdot d_s}\,\mathcal F[S_c x](R_s^T k).
$$

This model evaluates a NUFFT at the rotated sampling coordinates. It approximates a scanner-fixed receive array when the sensitivity changes induced by motion are negligible. Because the translation factor has unit modulus, it cancels in $A^H A$. The normal operator can therefore be expressed using a single NUFFT normal over the combined rotated sampling coordinates, with sensitivity weighting before and after the transform normal.

By default, the normal is evaluated by consecutive forward and adjoint transforms. With `toeplitz=True`, it uses a convolution with the sampling point spread function (PSF). `toeplitz=None` selects this implementation only when the CUDA octet backend is available. PSF construction adds an initialization cost, so the Toeplitz approach is useful primarily for repeated normal-operator evaluations at fixed poses. The octet implementation uses a more stringent forward/adjoint tolerance to reduce inconsistency between $A^H y$ and the PSF-based normal in iterative solvers (see {doc}`nufft`). The pose-fitting routines use consecutive transform applications rather than the Toeplitz approximation.

### Scanner-fixed sensitivity maps

{class}`~bartorch.linop.ShotSense` with `coil_frame="scanner"` applies rigid motion to the object before sensitivity weighting:

$$
A_s x = M_s F S T_s x,\qquad
(T_s x)(r)=x(R_s^T(r-d_s)).
$$

Here $S$ denotes the stationary receive maps, $F$ the Cartesian Fourier transform and $T_s$ the rigid transformation implemented using Fourier shears. The model also supports an object-fixed phase factor extracted from the sensitivity maps. At zero motion it reduces to ordinary SENSE; with spatially constant sensitivities the two motion models yield the same measurements, within numerical transform accuracy.

The scanner-fixed implementation precomputes sampled partitions and partial Fourier transforms at the first pose binding and reuses them across volumes. `ShotSense.posed` constructs the encoding for a new set of poses. Each shot computes the y-direction Fourier transform only for its acquired rows, while the z direction is transformed in full. The readout Fourier transform cancels in the normal operator. Supported CUDA backends fuse coil weighting, transforms and summation to avoid materializing the full coil-image array.

### Pose estimation

`estimate_rigid_motion` estimates the reference image and relative shot poses jointly by Gauss–Newton iterations, using conjugate gradients to solve each linearized system. The first shot defines the reference frame. Joint estimation can be poorly conditioned for strongly undersampled shots. `estimate_shot_poses` instead fits individual shot poses and complex gains against a fixed reference image; each shot has six pose parameters and two real gain parameters. Both routines use the coil frame of the supplied `ShotSense` model.
