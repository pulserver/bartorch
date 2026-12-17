# Capabilities

The behaviours of each public interface that a test holds, and what BART and bartorch each do. The concepts are in {doc}`../../explanations/index`.

## Execution model

:::{container} capabilities

- **Runs every BART command as a function of tensors, in this process.**

  Code: {mod}`bartorch.tools`. Tests: *every command is curated, derived or private* (`test_tools.py`); *fft matches numpy on two axes* (`test_core.py`).
- **Turns an error or a failed assertion inside BART into {class}`~bartorch.BartError`, with BART's message, and leaves the library ready for the next call.**

  Code: `bartorch_command` in `src/csrc/abi/api.c`. Tests: *a failing tool raises with BART's message*; *a failed assertion inside BART reaches the caller*; *a failed command leaves the next one free to run* (`test_core.py`).
- **Hands BART an operator's tensors without copying them, and copies a command's inputs because some commands write into theirs.**

  Code: `_dispatch.py`. Tests: *inputs are left untouched by a tool that writes into them*; *scratch inputs skip the copy* (`test_core.py`).
- **Runs an app with the same result as BART's command: bit for bit on a Cartesian grid, to round-off along a trajectory.**

  Code: {func}`~bartorch.apps.pics`. Tests: *the app is the tool to the last bit* (`test_apps.py`); *an assembled pics is the tool to the last bit* (`test_solve.py`).
- **Runs a solver as one call into BART, however many iterations it takes.**

  Code: {mod}`bartorch.optim`. Tests: *the solve is one call into the library*; *a BART operator is handed over as itself* (`test_solve.py`).
- **Keeps a CUDA tensor on its card, ordered against PyTorch's stream without synchronising.**

  Code: `src/csrc/abi/cuda.c`, `_ON_DEVICE` in `_dispatch.py`. Tests: *work is ordered against torch's stream without synchronising*; *every tool kept on the card answers there and agrees with the host*; *a tool that is not kept on the card still answers on it* (`test_cuda.py`).
- **Refuses a call whose tensors are on different devices, or on a device BART cannot reach, before BART sees them.**

  Code: `_dispatch.py`, `check_device` in `_operator.py`. Tests: *a command given inputs on two devices is refused before bart sees them*; *a device operand for a host operator is refused before bart sees it*; *a starting image on another device than the data is refused* (`test_cuda.py`).
- **Sets one thread count for BART, its FFT and FINUFFT, on the OpenMP runtime PyTorch has already loaded.**

  Code: {func}`~bartorch.set_num_threads`, `cmake/openmp.cmake`. Tests: *one thread count covers BART and the transform* (`test_finufft.py`); *threaded torch and threaded FINUFFT share one OpenMP runtime*; *loading modifies no installed file* (`test_openmp.py`).
- **Reads a `bart` command line, so a BART script runs with the name changed.**

  Code: {mod}`bartorch.cli`. Tests: *the app route answers what the command answers*; *an argument the reader cannot express goes to the command* (`test_cli.py`).

:::

### Division of responsibility

- **BART**: the commands, operators and iterations, compiled from the pinned
  revision of `pulserver/bart`.
- **bartorch**: the tensor boundary, error handling, device placement, and the
  substitutions, which change a result only within their own accuracy: FINUFFT
  for every non-uniform transform ({doc}`../../explanations/non-cartesian`), and the FFT, BLAS and
  LAPACK from MKL, PyTorch's library or SciPy.

## Data layout

:::{container} capabilities

- **Hands BART a tensor as its data pointer and its reversed shape, so a command works in the tensor's own memory.**

  Code: `_dispatch.py`, `_buffer.py`. Tests: *scratch inputs skip the copy*; *phantom shape follows c order* (`test_core.py`).
- **Takes tensor axis indices, negative ones included, wherever BART takes a bitmask or a dimension number.**

  Code: `axes_flags` in `_operator.py`. Tests: *negative tuple equiv positive*; *a negative axis needs no array*; *an index set is not reversed* (`test_flags.py`).
- **Lays out an operator's arrays compactly, batches first and the transformed axes last, rather than on sixteen positional dimensions.**

  Code: `_layout.py`. Tests: *encoding axes behind a batch are transformed a batch item at a time* (`test_finufft.py`); *it keeps the shapes sense uses* (`test_linop_mri.py`).
- **Computes the centred FFT, unnormalized like `bart fft` or unitary on request.**

  Code: {func}`~bartorch.fft`, {class}`~bartorch.linop.FFT`. Tests: *fft matches numpy on two axes*; *inverse fft round trips* (`test_core.py`); *the fft matches numpy however many axes are looped over* (`test_fft.py`).
- **Computes the NUFFT with a negative exponent and a $1/\sqrt{N}$ scaling, $N$ the number of image voxels.**

  Code: {func}`~bartorch.nufft`, {class}`~bartorch.linop.NUFFT`. Tests: *matches an explicit dft on a radial trajectory* (`test_finufft.py`).
- **Reads ISMRMRD raw data, from a file or a scanner's stream, into k-space placed by its counters, with the trajectory converted to grid units.**

  Code: {func}`~bartorch.io.read_mrd`, {func}`~bartorch.io.read_mrd_stream`. Tests: *readouts land where their counters place them*; *a stream reads as the file it would be written to*; *a 3d trajectory is not partitioned by the encoded depth*; *a trajectory in cycles per metre becomes grid units*; *a trajectory as a fraction of the bandwidth is scaled by the matrix* (`test_io.py`).
- **Reads and writes DICOM and NIfTI images with one RAS affine, so an image keeps its position across formats.**

  Code: {func}`~bartorch.io.read_dicom`, {func}`~bartorch.io.write_nifti`. Tests: *dicom and nifti agree on where a voxel is*; *nifti stores the affine nibabel reads* (`test_io.py`).
- **Reads and writes BART's CFL files.**

  Code: {func}`~bartorch.io.readcfl`, {func}`~bartorch.io.writecfl`. Tests: *roundtrip 2d*; *trailing ones stripped* (`test_cfl.py`).

:::

### Division of responsibility

- **BART**: the meaning of each of its sixteen dimensions, and the FFT and
  NUFFT conventions of its commands.
- **bartorch**: the reversal at the boundary, axis indices, the compact operator
  layout, and the file readers.
- **Other libraries**: `ismrmrd`, `pydicom` and `nibabel` parse the files (the
  `io` extra); a trajectory from `mri-nufft` or `sigpy` is rescaled by the caller.

## Encoding operators

:::{container} capabilities

- **Builds Cartesian, non-Cartesian and wave SENSE as one encoding form, applied a slab of coils at a time.**

  Code: {func}`~bartorch.linop.CartesianSense`, {class}`~bartorch.linop.NoncartesianSense`, {func}`~bartorch.linop.WaveSense`, `src/csrc/ops/sense.c`. Tests: *every encoding reports its transform*; *the slab loop is what ran the encoding* (`test_plan.py`); *a cartesian reconstruction is the same whatever the slab* (`test_sense.py`).
- **Contracts subspace coefficients with a temporal basis inside the encoding, with a normal kernel that does not grow with the frames.**

  Code: `basis=` of each constructor. Tests: *a subspace encoding is the model written out*; *the collapsed normal does not grow with the frames* (`test_linop_mri.py`); *a fused subspace encoding is the frames written out* (`test_plan.py`).
- **Corrects off-resonance by time segmentation around any encoding.**

  Code: {func}`~bartorch.linop.FieldCorrected`. Tests: *more segments is a better approximation*; *it wraps any encoding*; *a segmented nufft is the sum of its segments* (`test_linop_mri.py`).
- **Lowers a sum of terms written with `@` and `+` into one encoding, applied in one call however many terms it has.**

  Code: `linop/_plan.py`. Tests: *composing builds a description and nothing else*; *a sum written by hand is the contraction the planner lowers*; *a composition costs one application however many terms* (`test_plan.py`).
- **Lowers a phase per shot and a phase per slice (SMS) the same way.**

  Code: `linop/_plan.py`, `src/csrc/ops/sense.c`. Tests: *a shot phase is a contraction over the shots*; *a phase per slice is summed over on the far side*; *an echo phase with a basis is a contraction over the frames* (`test_plan.py`).
- **Reports the plan an operator was built into, including a fallback to BART's chain of operators.**

  Code: {attr}`~bartorch.linop.LinearOperator.plan`. Tests: *a plan reads as a sentence*; *a form the loop cannot take says so*; *a grid contraction is fused and a coil varying one is not* (`test_plan.py`).
- **Composes, adds, scales, slices, stacks and takes adjoints and normals of operators, and the result stays one BART operator with a correct adjoint.**

  Code: {class}`~bartorch.linop.LinearOperator`, {func}`~bartorch.linop.concatenate`, {func}`~bartorch.linop.hstack`, {func}`~bartorch.linop.block_diag`, {func}`~bartorch.linop.block`. Tests: *every combination stays one bart operator*; *the algebra keeps the adjoint honest* (`test_linop.py`); *each stays one bart operator* (`test_linop_combine.py`).
- **Takes an operator written in Python, by its forward and adjoint, into a BART composition and a BART solver.**

  Code: {class}`~bartorch.linop.LinearOperator`. Tests: *an operator written here chains with one of barts*; *an operator written here is solved by barts conjugate gradients* (`test_linop.py`).
- **Applies the normal operator through a kernel where one exists, and as the forward followed by the adjoint otherwise.**

  Code: {meth}`~bartorch.linop.LinearOperator.gram`, `toeplitz=`. Tests: *a pattern collapses into a kernel*; *a fused normal is the kernel written out*; *without toeplitz the normal is the two applications* (`test_plan.py`).

:::

### Division of responsibility

- **BART**: the operators the encodings are made of, its chains and sums of
  operators, the FFT on a device (cuFFT), and the solvers that iterate on the result.
- **bartorch**: the encoding executor, the planner that lowers a composition
  into it, and the callbacks that carry a Python operator into BART.
- **Other libraries**: FINUFFT for the NUFFT ({doc}`../../explanations/non-cartesian`), and
  mri-nufft for the time-segmentation coefficients
  {func}`~bartorch.linop.FieldCorrected` fits from a field map.

## Non-Cartesian transform

:::{container} capabilities

- **Computes the forward and adjoint NUFFT with FINUFFT on the CPU and cuFINUFFT on a CUDA device, to the transform's tolerance.**

  Code: {class}`~bartorch.linop.NUFFT`, `src/csrc/substitute/finufft.c`. Tests: *matches an explicit dft on a radial trajectory*; *adjoint identity holds*; *a trajectory on a card is transformed by cufinufft* (`test_finufft.py`).
- **Answers every NUFFT BART's commands build, and builds BART's gridder zero times.**

  Code: `src/csrc/substitute/nufft_finufft.c`. Tests: *nothing builds barts own nufft*; *barts nufft tool matches an explicit dft with finufft underneath*; *pics reconstructs the same image either way* (`test_finufft.py`).
- **Refuses a transform FINUFFT cannot serve, with the reason, instead of falling back to BART's gridder.**

  Code: {class}`~bartorch.BartError`, `bartorch_nufft_decline_text`. Tests: *a transform finufft cannot serve is an error rather than barts gridder*; *barts own gridder is reachable only from inside the package* (`test_finufft.py`).
- **Takes the requested oversampling and kernel width, as BART's `-o` and `-w` or as `oversampling` and `width`.**

  Code: {class}`~bartorch.linop.NUFFT`. Tests: *barts oversampling is finuffts upsampling*; *a kernel width asked for buys the accuracy that width buys*; *precision can be traded for a transform that fits* (`test_finufft.py`).
- **Runs coil calibration (`nlinv`, `ncalib`) at a tolerance of $10^{-6}$ on a grid oversampled by 2.**

  Code: `_CALIBRATES` in `_dispatch.py`. Tests: *a tool that calibrates gets the careful transform* (`test_finufft.py`).
- **Estimates density compensation weights for any trajectory, and carries weights inside the operator.**

  Code: {func}`~bartorch.estimate_density`, `weights=` of {class}`~bartorch.linop.NUFFT`. Tests: *the weight rises with radius*; *it beats the ramp on the image* (`test_density.py`); *weights multiply the transform and their conjugate its adjoint* (`test_finufft.py`).
- **Applies the normal operator as a convolution with a point spread function computed by FINUFFT, in every storage BART offers.**

  Code: `src/csrc/substitute/psf.c`, `toeplitz=`. Tests: *the toeplitz normal is the transform pair it stands for*; *a point spread function is the substituted transforms*; *every way bart stores a point spread function is served* (`test_finufft.py`).
- **Applies one operator to host and device arrays alike, planning on each side the first time it is used there.**

  Code: `src/csrc/substitute/nufft_finufft.c`. Tests: *one operator serves both sides of the bus* (`test_finufft.py`).

:::

### Division of responsibility

- **BART**: the NUFFT operator its commands build, and the storage and
  application of the point spread function's transfer function.
- **bartorch**: the substitution of FINUFFT under BART's NUFFT and point spread
  function, the conversion of `-o` and `-w`, and density estimation.
- **Other libraries**: FINUFFT and cuFINUFFT compute the transform. Gradients
  with respect to the trajectory or a field map are not computed here (the
  backward pass of an operator is its adjoint in the image or the samples);
  mri-nufft provides them.

## Regularizers

:::{container} capabilities

- **Builds every regularization term BART's `pics` accepts, from an object with axes rather than a `-R` string.**

  Code: {mod}`bartorch.priors`. Tests: *the terms are the ones barts parser knows*; *a term is the string the parser reads*; *an axis is an axis and not a bitmask*; *every term bart has can be asked for* (`test_solve.py`).
- **Applies a term's proximal operator on its own, with the bits BART's solvers get from it.**

  Code: {meth}`~bartorch.priors.Regularizer.prox`. Tests: *a term applied here is the one bart iterates with*; *the l1 term is a soft threshold at gamma times its weight* (`test_priors.py`).
- **Soft-thresholds a tensor element-wise or jointly over axes, and hard-thresholds it.**

  Code: {func}`~bartorch.soft_thresh`, {func}`~bartorch.hard_thresh`. Tests: *soft thresh is its closed form*; *joint soft thresh shrinks by the norm over the joint axes*; *hard thresh keeps what exceeds the threshold* (`test_wavelet_thresh.py`).
- **Reports each term's transform $G$ and the shape its proximal operator works on.**

  Code: {meth}`~bartorch.priors.Regularizer.transform_is_identity`, {meth}`~bartorch.priors.Regularizer.prox_shape`. Tests: *a wavelet term carries its transform inside the proximal operator*; *total variation thresholds the components of a gradient*; *the laplace term carries a real transform in front of it* (`test_priors.py`).
- **Builds a term once per image shape and hands the same operator to every solve.**

  Code: {meth}`~bartorch.priors.Regularizer.build`. Tests: *a term builds its operator once per shape* (`test_priors.py`); *a term is built once and handed over as it stands* (`test_solve.py`).
- **Cycle-spins the wavelet term by a random shift before every application, as BART's `pics` does, unless `randshift=False`.**

  Code: {class}`~bartorch.priors.Wavelet`. Tests: *cycle spinning makes the wavelet threshold a random one* (`test_priors.py`); *cycle spinning is on as it is for the tool* (`test_solve.py`).
- **Refuses a tensor that requires a gradient in BART's proximal operators, which have no backward pass.**

  Code: {meth}`~bartorch.priors.Regularizer.prox`. Tests: *the proximal operator refuses a gradient rather than dropping one* (`test_priors.py`).
- **Applies a denoiser in place of a term, on the image or on the codomain of a given transform.**

  Code: {class}`~bartorch.priors.ImplicitPrior`. Tests: *a denoiser stands where a term would* (`test_optim_functional.py`); *the alternating direction step splits where the denoiser acts* (`test_priors.py`).

:::

### Division of responsibility

- **BART**: each term's proximal operator and transform, built by
  `opt_reg_configure`, including the wavelet, thresholding and low-rank code.
- **bartorch**: the term objects and their axes, the proximal operator as a
  function, and the conversion between a complex image and the real planes a
  network takes.
- **A user's network, or deepinv's and MONAI's**: the denoiser behind an
  {class}`~bartorch.priors.ImplicitPrior`.

## Solvers

:::{container} capabilities

- **Runs BART's IST, FISTA, ADMM and primal-dual iterations, with BART's step sizes, penalty updates and stopping rules.**

  Code: {mod}`bartorch.optim`. Tests: *ist is barts ist*; *fista is barts fista*; *admm is barts admm*; *pridu is barts pridu* (`test_optim_iterators.py`).
- **Solves quadratic penalties, generalized Tikhonov included, by conjugate gradients, and refuses a proximal term there.**

  Code: {func}`~bartorch.optim.cg`, {class}`~bartorch.optim.Tikhonov`. Tests: *a quadratic penalty is the normal equations it claims*; *cg takes quadratic terms and not proximal ones* (`test_solve.py`).
- **Chooses the iteration from the terms in `apps.pics`, as BART's `pics` chooses it.**

  Code: `_chosen` in `apps/_pics.py`. Tests: *the iteration is the one the terms choose*; *the app is the tool to the last bit* (`test_apps.py`).
- **Refuses NIHT in `apps.pics` and `pics -R H` / `-R N` on the command line, with a message naming the cause: BART's NIHT iteration applies the normal operator in place, which the operator it is handed asserts against.**

  Code: `_NO_NIHT` in `apps/_pics.py`, `Refused` in `cli/_argv.py`. Tests: *niht is refused by name* (`test_apps.py`); *a hard thresholding term fails the command line and says why* (`test_cli.py`).
- **Refuses a term on a transform in IST and FISTA, which BART would threshold on the image instead.**

  Code: `_refuse_transform` in `optim/_blocks.py`. Tests: *the thresholding iterations refuse a term over a transform*; *the proximal iterations take one term* (`test_optim_iterators.py`); *a first term over a transform is not thresholded on the image* (`test_apps.py`).
- **Estimates the largest eigenvalue of the normal operator by power iteration, and divides the step by it on request.**

  Code: {func}`~bartorch.optim.maxeigen`, `eigen=True`. Tests: *the largest eigenvalue is the operator the step divides by*; *the step is divided by the estimate* (`test_optim_iterators.py`).
- **Estimates the data scaling BART's reconstructions divide by, on a grid and along a trajectory.**

  Code: {func}`~bartorch.optim.data_scaling`. Tests: *the estimated scaling is the one the tool estimates*; *the scaling for a trajectory is the other branch* (`test_solve.py`).
- **Counts ADMM's `maxiter` in inner conjugate-gradient iterations, as BART does.**

  Code: {func}`~bartorch.optim.admm`. Tests: *barts budget is inner applications and not outer steps* (`test_optim_iterators.py`).
- **Exposes each iteration as a block with `start`, a step and `output`, whose loop is the solver.**

  Code: {class}`~bartorch.optim.FISTABlock` and the other blocks. Tests: *a stack with nothing learned is the solver to the bit* (`test_optim_blocks.py`).
- **Solves a nonlinear model by IRGNM, with any of these solvers inside each Gauss-Newton step.**

  Code: {func}`~bartorch.nlop.irgnm`. Tests: *the python loop with conjugate gradients is the library to the last bit*; *a proximal inner solver reaches the same answer at no threshold* (`test_nlop_irgnm.py`).

:::

### Division of responsibility

- **BART**: the iterations, their step and penalty rules, the power iteration
  and the scaling estimate, configured through `italgo_config` and `lsqr2` as
  `pics` configures them.
- **bartorch**: the solver objects and step blocks, the choice in `apps.pics`,
  and the refusals of what BART would assert on or compute silently wrong.
- **BlochSim**: the signal models IRGNM fits ({doc}`../../explanations/nonlinear`).

## Model-based reconstruction

:::{container} capabilities

- **Represents a nonlinear operator with its value, its derivative at a point and the adjoint of that derivative, composable with linear operators by `@`.**

  Code: {mod}`bartorch.nlop`. Tests: *a derivative agrees with a finite difference*; *a Jacobian is a linear operator with the adjoint identity*; *a linear operator still composes with a nonlinear one* (`test_nlop_algebra.py`).
- **Runs iteratively regularized Gauss-Newton with the same arithmetic as BART's own loop, to the last bit.**

  Code: {func}`~bartorch.nlop.irgnm`, {class}`~bartorch.nlop.IRGNMBlock`. Tests: *the loop without an inner solver is the first form to the last bit*; *the Python loop with conjugate gradients is the library to the last bit* (`test_nlop_irgnm.py`).
- **Solves each linearized problem with any solver of {mod}`bartorch.optim`, whose regularization terms then penalize the step.**

  Code: `irgnm(..., inner=...)`. Tests: *an unregularized inner solver reaches the same answer*; *a threshold pulls the answer away from the unregularized one* (`test_nlop_irgnm.py`).
- **Estimates image and coil sensitivities jointly, as `nlinv` does, with the coils under a Sobolev weighting.**

  Code: {class}`~bartorch.nlop.NonlinearSense`, {func}`~bartorch.tools.nlinv`. Tests: *a Cartesian fit is the nlinv tool to the last bit*; *the coil weighting damps high spatial frequencies* (`test_nlop_mri.py`).
- **Wraps a signal model over parameter maps (inversion recovery, multi-echo decay, any BlochSim simulator) as a nonlinear operator, from its value, derivative and adjoint products, without forming a Jacobian.**

  Code: {class}`~bartorch.nlop.SignalModel`, {func}`~bartorch.nlop.BlochSignalModel`. Tests: *the multi-echo decay is what BART computes*; *the adjoint is the adjoint of the derivative*; *any model with the products is an operator* (`test_nlop_blochsim.py`); *the Look-Locker recovery is BART's* (`test_signal_models.py`).
- **Keeps each bounded parameter inside its bounds at every iterate, and returns named maps in their own units.**

  Code: {meth}`~bartorch.nlop.SignalModel.initial`, {meth}`~bartorch.nlop.SignalModel.split`. Tests: *a bound keeps every iterate physical*; *a starting point and the maps it stands for round trip* (`test_nlop_blochsim.py`).
- **Fits a signal model voxel by voxel to images, or directly to k-space with known or jointly estimated coils.**

  Code: {func}`~bartorch.apps.mobafit`, {func}`~bartorch.apps.moba`. Tests: *a decay is fitted to the time it was made from*; *moba fits the decay behind known coils*; *moba estimates the coils with the decay* (`test_apps.py`).
- **Answers a `moba` or `mobafit` command line with the app, to the tolerance of a fit, and sends one the app cannot express to BART's command.**

  Code: {mod}`bartorch.cli`. Tests: *moba writes the command's maps to the tolerance of a fit*; *a moba the app cannot express goes to the command*; *a mobafit the app cannot express goes to the command* (`test_cli.py`).

:::

### Division of responsibility

- **BART**: the Gauss-Newton step and its conjugate-gradient inverse, the
  `noir` coil model, and the `moba` and `mobafit` commands a command line falls
  back to.
- **bartorch**: the operator algebra, the step written out in Python, and the
  apps that assemble `moba` from them, and `mobafit`'s per-voxel
  Levenberg-Marquardt.
- **BlochSim**: the signal models, their derivatives and the bounded
  parameterisation.

## Learned reconstruction

:::{container} capabilities

- **Records an operator application for autograd with the adjoint as its backward pass, and a nonlinear operator's with the adjoint of its derivative.**

  Code: {class}`~bartorch.linop.LinearOperator`, {class}`~bartorch.nlop.NonlinearOperator`. Tests: *the backward pass is the adjoint and not the transpose*; *a nonlinear operator's backward pass is its adjoint derivative* (`test_linop.py`).
- **Differentiates a conjugate-gradient solve implicitly, by one further solve, whatever the number of iterations it ran.**

  Code: {func}`~bartorch.optim.cg`. Tests: *the solve differentiates to its data*; *the gradient is the solve's and not the iterations it took* (`test_optim_autograd.py`).
- **Refuses a gradient through a BART proximal operator rather than dropping it, and holds a term fixed on request.**

  Code: {meth}`Regularizer.detach() <bartorch.priors.Regularizer.detach>`. Tests: *a BART term refuses rather than giving a wrong gradient*; *freezing a term changes no numbers* (`test_optim_autograd.py`).
- **Puts a network in the proximal step of any iteration block, with a noise level or penalty that may change from one iteration to the next.**

  Code: {class}`~bartorch.priors.ImplicitPrior`, {class}`~bartorch.learning.UNet`, {class}`~bartorch.learning.ComplexNet`. Tests: *a denoiser stands where a regularizer does*; *the gradient reaches the image and the network's weights* (`test_learning.py`); *the denoiser is given each iteration's sigma and index* (`test_learning_blocks.py`).
- **Unrolls an iteration block a fixed number of times, end to end, per iteration (`detach`) or with checkpointing, the same image in each case.**

  Code: {class}`~bartorch.learning.Unrolled`. Tests: *a frozen stack is the solver to the bit*; *checkpointing changes neither the image nor the gradient*; *a detached stack is the same image and the last step's gradient* (`test_learning.py`).
- **Iterates a block to its fixed point and differentiates there, at the memory of one step, and refuses a step that changes with the iteration.**

  Code: {class}`~bartorch.optim.FixedPoint`. Tests: *the answer is a fixed point*; *the gradient is the one finite differences measure*; *a step that changes has no fixed point* (`test_optim_fixed_point.py`).
- **Applies a network to an image on the host patch by patch on a card, under bfloat16 or float16, with the result of the whole application.**

  Code: {class}`~bartorch.learning.Patchwise`. Tests: *patchwise inference from the host is the whole application*; *mixed precision is bfloat16 or float16 on a card and none on the host* (`test_learning_blocks.py`).
- **Trains an unrolled network in three stages: the denoiser alone, one iteration at a time, then end to end.**

  Code: {class}`~bartorch.learning.Reconstruction`. Tests: *the unrolled stages train in a trainer*; *greedy training needs a detached stack and a block whose image it can reach* (`test_learning_training.py`).
- **Splits the acquired samples for self-supervised training, and scores the held-out k-space with SSDU's loss.**

  Code: {func}`~bartorch.learning.split`. Tests: *the split partitions the acquired samples and spares the centre* (`test_learning_blocks.py`); *the self-supervised loss is SSDU's on the held-out samples* (`test_learning_training.py`).
- **Gives a voxel-wise spread from repeated randomized reconstructions and calibrates it to a coverage.**

  Code: {func}`~bartorch.learning.moments`, {func}`~bartorch.learning.calibrate`. Tests: *the running moments are torch's mean and variance*; *calibrating unit normal errors gives the normal quantile* (`test_learning_blocks.py`).

:::

### Division of responsibility

- **BART**: the encoding operators, the steps of each iteration and the
  proximal operators of its regularizers.
- **bartorch**: autograd through those, the iteration blocks and
  {class}`~bartorch.learning.Unrolled`, the networks for complex images,
  patchwise inference, sample splitting, uncertainty, and
  {func}`~bartorch.interop.to_deepinv`, which presents an operator as a deepinv
  `LinearPhysics`.
- **deepinv, MONAI and torchmetrics** provide losses, metrics and samplers;
  **torchio** datasets, augmentation and patch sampling; **Lightning** the
  training loop, checkpoints and early stopping.

## Performance

:::{container} capabilities

- **Runs on the device of its tensors: OpenMP threads on the host, cuFFT, cuBLAS and cuFINUFFT on a CUDA card.**

  Code: `src/csrc/abi/cuda.c`. Tests: *a tool on a device tensor returns a device tensor*; *an operator applies on the device* (`test_cuda.py`).
- **Sets one thread count for BART, its FFT and FINUFFT's host transforms.**

  Code: {func}`~bartorch.set_num_threads`. Tests: *one thread count covers bart and the transform* (`test_finufft.py`).
- **Takes every BLAS and LAPACK routine from a compiled library in the process, MKL first, and reports which one serves each.**

  Code: `_backend.py`, {func}`~bartorch.show_config`. Tests: *every blas and lapack routine comes from a compiled library*; *lapack is served by a library not by the built in reference*; *an installed mkl serves every routine* (`test_core.py`).
- **Executes BART's FFT with MKL's DFTI where a source has it, and with the transform compiled into the library otherwise.**

  Code: `src/csrc/substitute/fft.cpp`. Tests: *mkl and the built in transform agree*; *every plan a reconstruction makes goes to mkl*; *the fft reports where it came from* (`test_fft.py`).
- **Computes a centred FFT as BART's plain transform between two modulations: {func}`bartorch.fft` puts them in one pass either side of an out-of-place transform, and the Cartesian SENSE operator puts them on the image once and into the pattern wherever every transformed axis is even.**

  Code: `bartorch_fft` in `src/csrc/ops/ops.c`, `bartorch_grid_fold` in `src/csrc/ops/grid.c`. Tests: *the fft is the command to round off*; *the centred fft is torchs shifted transform*; *the folded encoding is the centred one* (`test_centring.py`).
- **Runs FINUFFT at the newest x86-64 instruction-set level the processor supports, or the one `BARTORCH_FINUFFT_SIMD` names.**

  Code: `_finufft.py`. Tests: *the newest level the processor runs is the default*; *the environment names the level plans start at*; *every simd level matches an explicit dft*; *a plan keeps the level it was made at* (`test_finufft.py`).
- **Computes FINUFFT's FFT with oneMKL where the process has it, loading no second MKL or OpenMP runtime.**

  Code: `src/csrc/substitute/fftw_bind.c`. Tests: *onemkl is the default fft where the process has it*; *finufft on onemkl loads no mkl or openmp runtime of its own* (`test_finufft.py`).
- **Plans the NUFFT at a tolerance of $10^{-3}$ on a grid oversampled by 1.25, and calibrating tools at $10^{-6}$ on a grid oversampled by 2.**

  Code: `_finufft.py`, `_CALIBRATES` in `_dispatch.py`. Tests: *precision can be traded for a transform that fits*; *a tool that calibrates gets the careful transform* (`test_finufft.py`).
- **Runs BART on one to eight CUDA streams, and keeps or returns freed device memory.**

  Code: {func}`~bartorch.set_cuda_streams`, {func}`~bartorch.use_cuda_memcache`. Tests: *more than one stream can be asked for*; *stream count is rejected outside barts range* (`test_cuda.py`).

:::

### Division of responsibility

- **BART**: the parallel loops of its commands and operators, and cuFFT and
  cuBLAS on a device.
- **bartorch**: which library serves each routine, the thread count, the
  FINUFFT instruction-set level and its tolerance and grid.
- **Other libraries**: MKL (the `mkl` extra), PyTorch's library and SciPy's
  OpenBLAS for BLAS, LAPACK and the FFT; FINUFFT and cuFINUFFT for the NUFFT;
  PyTorch's OpenMP runtime for the threads ({ref}`openmp-runtime`).
