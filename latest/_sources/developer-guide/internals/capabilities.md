# Capabilities

Implementation inventory and associated regression tests. Each row describes a supported configuration or an explicit restriction, not a general guarantee of numerical equivalence. Test files are in `tests/`. For conceptual background, see {doc}`../../explanations/index`.

## Execution model

| Capability | Implementation | Validation |
| --- | --- | --- |
| Direct execution of selected BART commands on PyTorch tensors | {mod}`bartorch.tools` | `test_tools.py`, `test_core.py` |
| BART errors and assertion failures become {class}`~bartorch.BartError` exceptions without terminating Python; the diagnostic is retained. | `bartorch_command` in `src/csrc/abi/api.c` | `test_core.py` |
| Compatible operator tensors are passed without copying. Command inputs are copied by default to prevent in-place modification. | `_dispatch.py` | `test_core.py` |
| Supported reconstruction configurations: bitwise agreement in the recorded Cartesian tests and numerical agreement in non-Cartesian comparisons. | {func}`~bartorch.apps.pics` | `test_apps.py`, `test_solve.py` |
| Native solver iterations execute in a single library call. | {mod}`bartorch.optim` | `test_solve.py` |
| CUDA tensor execution is ordered relative to PyTorch streams without device-wide synchronization. | `src/csrc/abi/cuda.c`, `_ON_DEVICE` in `_dispatch.py` | `test_cuda.py` |
| Input devices are validated before execution. | `_dispatch.py`, `check_device` in `_operator.py` | `test_cuda.py` |
| One thread-count setting controls BART, FFT and FINUFFT using PyTorch's OpenMP runtime. | {func}`~bartorch.set_num_threads`, `cmake/openmp.cmake` | `test_finufft.py`, `test_openmp.py` |
| BART command-line syntax is supported independently of the Python export set. | {mod}`bartorch.cli` | `test_cli.py` |

### Division of responsibility

- **BART**: the commands, operators and iterations, compiled from the pinned
  revision of `pulserver/bart`.
- **bartorch**: the tensor boundary, error handling, device placement, and the Fourier-transform and linear-algebra substitutions: FINUFFT
  for non-uniform transforms ({doc}`../../explanations/non-cartesian`), and the FFT, BLAS and
  LAPACK from MKL, PyTorch's library or SciPy.

## Data layout

| Capability | Implementation | Validation |
| --- | --- | --- |
| Contiguous compatible tensors are passed by pointer and reversed dimension vector. | `_dispatch.py`, `_buffer.py` | `test_core.py` |
| Tensor axis indices, including negative indices, are converted to BART bitmasks or dimension numbers. | `axes_flags` in `_operator.py` | `test_flags.py` |
| Compact operator layouts place batch axes first and spatial axes last. | `_layout.py` | `test_finufft.py`, `test_linop_mri.py` |
| Centred FFT with BART normalization or optional unitary normalization. | {func}`~bartorch.fft`, {class}`~bartorch.linop.FFT` | `test_core.py`, `test_fft.py` |
| NUFFT with a negative forward exponent and normalization $1/\sqrt{N}$, where $N$ is the number of image voxels. | {func}`~bartorch.nufft`, {class}`~bartorch.linop.NUFFT` | `test_finufft.py` |
| ISMRMRD file and stream readers index k-space by acquisition counters and return trajectories in grid units. | {func}`~bartorch.io.read_mrd`, {func}`~bartorch.io.read_mrd_stream` | `test_io.py` |
| DICOM and NIfTI readers and writers preserve image geometry in a common RAS affine. | {func}`~bartorch.io.read_dicom`, {func}`~bartorch.io.write_nifti` | `test_io.py` |
| BART CFL readers and writers. | {func}`~bartorch.io.readcfl`, {func}`~bartorch.io.writecfl` | `test_cfl.py` |

### Division of responsibility

- **BART**: the meaning of each of its sixteen dimensions, and the FFT and
  NUFFT conventions of its commands.
- **bartorch**: the reversal at the boundary, axis indices, the compact operator
  layout, and the file readers.
- **Other libraries**: `ismrmrd`, `pydicom` and `nibabel` parse the files; a trajectory from `mri-nufft` or `sigpy` is rescaled by the caller.

## Encoding operators

| Capability | Implementation | Validation |
| --- | --- | --- |
| Cartesian, non-Cartesian and wave SENSE share an encoding representation and support coil batching. | {func}`~bartorch.linop.CartesianSense`, {class}`~bartorch.linop.NoncartesianSense`, {func}`~bartorch.linop.WaveSense`, `src/csrc/ops/sense.c` | `test_plan.py`, `test_sense.py` |
| Subspace coefficient contraction is performed within the encoding; normal-kernel size is independent of the number of frames. | `basis=` of each constructor | `test_linop_mri.py`, `test_plan.py` |
| Time-segmented off-resonance correction of linear encodings. | {func}`~bartorch.linop.FieldCorrected` | `test_linop_mri.py` |
| Supported sums of composed encoding operators are fused into one encoding. | `linop/_plan.py` | `test_plan.py` |
| Shot-dependent phase and simultaneous multislice encoding use the same representation. | `linop/_plan.py`, `src/csrc/ops/sense.c` | `test_plan.py` |
| Execution-plan inspection identifies fused execution and fallback operator composition. | {attr}`~bartorch.linop.LinearOperator.plan` | `test_plan.py` |
| Operator composition, addition, scaling, restriction, stacking, adjoints and normals preserve the native operator interface and the adjoint relationship. | {class}`~bartorch.linop.LinearOperator`, {func}`~bartorch.linop.concatenate`, {func}`~bartorch.linop.hstack`, {func}`~bartorch.linop.block_diag`, {func}`~bartorch.linop.block` | `test_linop.py`, `test_linop_combine.py` |
| Python-defined forward and adjoint callbacks can be used in compositions and BART solvers. | {class}`~bartorch.linop.LinearOperator` | `test_linop.py` |
| Normal-operator application uses an available kernel or consecutive forward and adjoint applications. | {meth}`~bartorch.linop.LinearOperator.gram`, `toeplitz=` | `test_plan.py` |

### Division of responsibility

- **BART**: primitive operators, operator composition, CUDA FFTs (cuFFT), and iterative solvers.
- **bartorch**: the encoding executor, composition planner, and Python callback interface.
- **Other libraries**: FINUFFT for the NUFFT ({doc}`../../explanations/non-cartesian`), and
  mri-nufft for time-segmentation coefficients fitted from a field map by
  {func}`~bartorch.linop.FieldCorrected`.

## Non-Cartesian transform

| Capability | Implementation | Validation |
| --- | --- | --- |
| Forward and adjoint NUFFT using FINUFFT on CPU and cuFINUFFT on CUDA, with a specified numerical tolerance. | {class}`~bartorch.linop.NUFFT`, `src/csrc/substitute/finufft.c` | `test_finufft.py` |
| BART commands use the embedded FINUFFT NUFFT implementation. | `src/csrc/substitute/nufft_finufft.c` | `test_finufft.py` |
| Unsupported FINUFFT configurations raise an error; BART gridding is not an implicit fallback. | {class}`~bartorch.BartError`, `bartorch_nufft_decline_text` | `test_finufft.py` |
| Oversampling and kernel width are configurable through Python or the CLI. | {class}`~bartorch.linop.NUFFT` | `test_finufft.py` |
| Nonlinear coil calibration uses tolerance $10^{-6}$ and oversampling factor 2. | `_CALIBRATES` in `_dispatch.py` | `test_finufft.py` |
| Density compensation for arbitrary supported trajectories; optional sample weights are included in the encoding. | {func}`~bartorch.estimate_density`, `weights=` of {class}`~bartorch.linop.NUFFT` | `test_density.py`, `test_finufft.py` |
| Toeplitz normal operators use FINUFFT-generated PSFs in the storage formats supported by BART. | `src/csrc/substitute/psf.c`, `toeplitz=` | `test_finufft.py` |
| CPU and CUDA plans are initialized lazily according to the device of the input tensor. | `src/csrc/substitute/nufft_finufft.c` | `test_finufft.py` |

### Division of responsibility

- **BART**: the command-level NUFFT operator interface, PSF storage and transfer-function multiplication.
- **bartorch**: the FINUFFT-based NUFFT and PSF implementation, the conversion of `-o` and `-w`, and density estimation.
- **Other libraries**: FINUFFT and cuFINUFFT compute the transform. Gradients
  with respect to the trajectory or a field map are not computed here (the
  backward pass of an operator is its adjoint in the image or the samples);
  mri-nufft provides them.

## Regularizers

| Capability | Implementation | Validation |
| --- | --- | --- |
| Python objects expose BART regularization terms with axis-index parameters. | {mod}`bartorch.priors` | `test_solve.py` |
| Standalone proximal operators use the same numerical implementation as the BART solvers. | {meth}`~bartorch.priors.Regularizer.prox` | `test_priors.py` |
| Elementwise and joint soft thresholding, and elementwise hard thresholding. | {func}`~bartorch.soft_thresh`, {func}`~bartorch.hard_thresh` | `test_wavelet_thresh.py` |
| Each term exposes its transform $G$ and proximal-operator input shape. | {meth}`~bartorch.priors.Regularizer.transform_is_identity`, {meth}`~bartorch.priors.Regularizer.prox_shape` | `test_priors.py` |
| Regularizer construction is cached by image shape. | {meth}`~bartorch.priors.Regularizer.build` | `test_priors.py`, `test_solve.py` |
| Wavelet cycle spinning uses a random shift per application unless `randshift=False`. | {class}`~bartorch.priors.Wavelet` | `test_priors.py`, `test_solve.py` |
| Unsupported gradients through BART proximal operators raise an error. | {meth}`~bartorch.priors.Regularizer.prox` | `test_priors.py` |
| Plug-and-play denoisers operate in image space or the codomain of a regularization transform. | {class}`~bartorch.priors.ImplicitPrior` | `test_optim_functional.py`, `test_priors.py` |

### Division of responsibility

- **BART**: each term's proximal operator and transform, built by
  `opt_reg_configure`, including the wavelet, thresholding and low-rank code.
- **bartorch**: regularizer objects, axis parameters, the standalone proximal interface, and
  conversion between complex images and real-valued network inputs.
- **User-defined networks, DeepInverse and MONAI**: denoisers for an
  {class}`~bartorch.priors.ImplicitPrior`.

## Solvers

| Capability | Implementation | Validation |
| --- | --- | --- |
| IST, FISTA, ADMM and primal-dual solvers use BART's iteration, step, penalty and stopping rules. | {mod}`bartorch.optim` | `test_optim_iterators.py` |
| CG solves quadratic objectives, including generalized Tikhonov penalties, but does not accept nonquadratic proximal terms. | {func}`~bartorch.optim.cg`, {class}`~bartorch.optim.Tikhonov` | `test_solve.py` |
| `apps.pics` selects the solver according to the regularization terms, following BART's selection rules. | `_chosen` in `apps/_pics.py` | `test_apps.py` |
| NIHT and CLI hard-thresholding terms are unsupported because BART's NIHT requires in-place normal application, which its least-squares operator prohibits. | `_NO_NIHT` in `apps/_pics.py`, `Refused` in `cli/_argv.py` | `test_apps.py`, `test_cli.py` |
| IST and FISTA reject terms with an explicit transform rather than applying the proximal operator to the wrong variable. | `_refuse_transform` in `optim/_blocks.py` | `test_optim_iterators.py`, `test_apps.py` |
| Power iteration estimates the largest eigenvalue of the normal operator for optional step-size normalization. | {func}`~bartorch.optim.maxeigen`, `eigen=True` | `test_optim_iterators.py` |
| BART-compatible data scaling for Cartesian and non-Cartesian reconstruction. | {func}`~bartorch.optim.data_scaling` | `test_solve.py` |
| ADMM's iteration budget counts inner conjugate-gradient iterations, not outer steps. | {func}`~bartorch.optim.admm` | `test_optim_iterators.py` |
| Individual solver iterations expose initialization, update and output methods. | {class}`~bartorch.optim.FISTABlock` and the other blocks | `test_optim_blocks.py` |
| IRGNM supports the linear solvers for each Gauss–Newton subproblem. | {func}`~bartorch.nlop.irgnm` | `test_nlop_irgnm.py` |

### Division of responsibility

- **BART**: the iterations, their step and penalty rules, the power iteration
  and the scaling estimate, configured through `italgo_config` and `lsqr2` as
  `pics` configures them.
- **bartorch**: solver objects, iteration blocks, algorithm selection in `apps.pics`,
  and explicit errors for unsupported configurations.
- **BlochSim**: the signal models IRGNM fits ({doc}`../../explanations/nonlinear`).

## Model-based reconstruction

| Capability | Implementation | Validation |
| --- | --- | --- |
| Nonlinear operators expose evaluation, Jacobian and Jacobian-adjoint products and composition with linear operators. | {mod}`bartorch.nlop` | `test_nlop_algebra.py` |
| Iteratively regularized Gauss–Newton agrees bitwise with BART in the recorded comparison. | {func}`~bartorch.nlop.irgnm`, {class}`~bartorch.nlop.IRGNMBlock` | `test_nlop_irgnm.py` |
| Each linearized problem supports a solver and regularization terms from {mod}`bartorch.optim`. | `irgnm(..., inner=...)` | `test_nlop_irgnm.py` |
| Joint image and coil sensitivity estimation using Sobolev-weighted coil coefficients. | {class}`~bartorch.nlop.NonlinearSense`, {func}`~bartorch.tools.nlinv` | `test_nlop_mri.py` |
| BlochSim signal models provide nonlinear evaluation and derivative products without assembling a Jacobian. | {class}`~bartorch.nlop.SignalModel`, {func}`~bartorch.nlop.BlochSignalModel` | `test_nlop_blochsim.py`, `test_signal_models.py` |
| Bounded parameterizations constrain all iterates and return parameter maps in physical units. | {meth}`~bartorch.nlop.SignalModel.initial`, {meth}`~bartorch.nlop.SignalModel.split` | `test_nlop_blochsim.py` |
| Voxelwise fitting to images or direct fitting to k-space with known or jointly estimated sensitivities. | {func}`~bartorch.apps.mobafit`, {func}`~bartorch.apps.moba` | `test_apps.py` |
| Compatible model-based CLI requests use the Python apps; unsupported argument combinations execute the corresponding BART command. | {mod}`bartorch.cli` | `test_cli.py` |

### Division of responsibility

- **BART**: Gauss–Newton updates, conjugate-gradient subproblems, the
  `noir` coil model, and the native `moba` and `mobafit` commands.
- **bartorch**: operator algebra, Python iteration blocks, model-based reconstruction
  apps, and voxelwise Levenberg–Marquardt fitting.
- **BlochSim**: the signal models, their derivatives and the bounded
  parameterisation.

## Learned reconstruction

| Capability | Implementation | Validation |
| --- | --- | --- |
| Autograd uses operator adjoints for linear applications and Jacobian adjoints for nonlinear applications. | {class}`~bartorch.linop.LinearOperator`, {class}`~bartorch.nlop.NonlinearOperator` | `test_linop.py` |
| Implicit differentiation of a CG solution requires one additional solve, independent of forward iteration count. | {func}`~bartorch.optim.cg` | `test_optim_autograd.py` |
| Unsupported proximal-operator gradients raise an error; terms can be detached explicitly. | {meth}`Regularizer.detach() <bartorch.priors.Regularizer.detach>` | `test_optim_autograd.py` |
| Neural-network proximal steps support iteration-dependent noise levels and penalties. | {class}`~bartorch.priors.ImplicitPrior`, {class}`~bartorch.learning.UNet`, {class}`~bartorch.learning.ComplexNet` | `test_learning.py`, `test_learning_blocks.py` |
| Unrolling supports end-to-end gradients, detached iterations and checkpointing; the forward result is unchanged by these differentiation settings. | {class}`~bartorch.learning.Unrolled` | `test_learning.py` |
| Implicit differentiation of a converged, iteration-independent fixed point retains the state of one step. | {class}`~bartorch.optim.FixedPoint` | `test_optim_fixed_point.py` |
| Mixed-precision CUDA patch evaluation supports full images stored in CPU memory. | {class}`~bartorch.learning.Patchwise` | `test_learning_blocks.py` |
| Staged training: denoiser pretraining, greedy iteration training and end-to-end training. | {class}`~bartorch.learning.Reconstruction` | `test_learning_training.py` |
| SSDU partitions the acquired samples into reconstruction and held-out loss subsets. | {func}`~bartorch.learning.split` | `test_learning_blocks.py`, `test_learning_training.py` |
| Uncertainty estimation uses voxelwise reconstruction variability and empirical coverage calibration. | {func}`~bartorch.learning.moments`, {func}`~bartorch.learning.calibrate` | `test_learning_blocks.py` |

### Division of responsibility

- **BART**: the encoding operators, the steps of each iteration and the
  proximal operators of its regularizers.
- **bartorch**: autograd through those, the iteration blocks and
  {class}`~bartorch.learning.Unrolled`, the networks for complex images,
  patchwise inference, sample splitting, uncertainty, and
  {func}`~bartorch.interop.to_deepinv`, which adapts a linear operator to DeepInverse's
  `LinearPhysics` interface.
- **deepinv, MONAI and torchmetrics** provide losses, metrics and samplers;
  **torchio** datasets, augmentation and patch sampling; **Lightning** the
  training loop, checkpoints and early stopping.

## Performance

| Capability | Implementation | Validation |
| --- | --- | --- |
| OpenMP CPU execution; cuFFT, cuBLAS and cuFINUFFT on CUDA. | `src/csrc/abi/cuda.c` | `test_cuda.py` |
| A common thread-count setting covers BART, FFT and FINUFFT CPU transforms. | {func}`~bartorch.set_num_threads` | `test_finufft.py` |
| BLAS and LAPACK routines resolve individually from compiled libraries, with MKL preferred; configuration reports their sources. | `_backend.py`, {func}`~bartorch.show_config` | `test_core.py` |
| CPU FFT uses MKL DFTI when available or the compiled pocketfft implementation otherwise. | `src/csrc/substitute/fft.cpp` | `test_fft.py` |
| Centred FFT modulations are fused into the Cartesian SENSE execution path for even-length transform axes; standalone FFT uses out-of-place transforms with separate modulation passes. | `bartorch_fft` in `src/csrc/ops/ops.c`, `bartorch_grid_fold` in `src/csrc/ops/grid.c` | `test_centring.py` |
| FINUFFT selects the highest supported x86-64 instruction-set level unless overridden by `BARTORCH_FINUFFT_SIMD`. | `_finufft.py` | `test_finufft.py` |
| FINUFFT uses oneMKL FFT when available without loading an additional MKL or OpenMP runtime. | `src/csrc/substitute/fftw_bind.c` | `test_finufft.py` |
| Default NUFFT tolerance $10^{-3}$, oversampling 1.25; calibration tolerance $10^{-6}$, oversampling 2. | `_finufft.py`, `_CALIBRATES` in `_dispatch.py` | `test_finufft.py` |
| CUDA stream count and device-memory caching are configurable. | {func}`~bartorch.set_cuda_streams`, {func}`~bartorch.use_cuda_memcache` | `test_cuda.py` |

### Division of responsibility

- **BART**: parallel command and operator loops, cuFFT and cuBLAS.
- **bartorch**: backend selection, OpenMP thread count, FINUFFT instruction-set selection,
  transform tolerance and oversampling.
- **Other libraries**: MKL (the `mkl` extra), PyTorch's library and SciPy's
  OpenBLAS for BLAS, LAPACK and the FFT; FINUFFT and cuFINUFFT for the NUFFT;
  PyTorch's OpenMP runtime for the threads ({ref}`openmp-runtime`).
