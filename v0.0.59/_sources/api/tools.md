# Tools

`bartorch.tools` provides simulation, sampling, calibration, preprocessing, image and data corrections, and rigid-motion estimation. It exposes supported BART commands as in-process functions alongside native Python tools. Array arguments and results are C-order tensors with reversed BART dimensions ({doc}`../explanations/data-layout`), and axes are specified by indices. Functions marked *wrapped* have hand-written signatures; the others use keyword arguments generated from BART's command declarations. BART command calls are not recorded by autograd.

For differentiable reconstruction pipelines and operators, see {mod}`bartorch.apps`, {mod}`bartorch.linop` and {mod}`bartorch.optim`.

```{eval-rst}
.. py:module:: bartorch.tools
.. currentmodule:: bartorch.tools
```

## Simulation

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.phantom` | Analytical phantom as an image or as k-space, optionally with coils or along a trajectory (wrapped) |
| {obj}`~bartorch.tools.coils` | Analytical coil sensitivities |
| {obj}`~bartorch.tools.fakeksp` | K-space from an image and sensitivities |
| {obj}`~bartorch.tools.noise` | Additive complex Gaussian noise |

## Sampling and trajectories

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.traj` | Cartesian, radial and golden-angle trajectories in grid units (wrapped) |
| {obj}`~bartorch.tools.grid` | Sampling grid coordinates in image space or k-space |
| {obj}`~bartorch.tools.pattern` | Sampling pattern of a k-space array |
| {obj}`~bartorch.tools.poisson` | Poisson-disc sampling pattern |
| {obj}`~bartorch.tools.upat` | Regular undersampling pattern with a fully sampled centre |
| {obj}`~bartorch.tools.raga` | Indices of a RAGA (rational approximation of the golden angle) radial ordering |
| {obj}`~bartorch.tools.grog` | Radial data gridded onto a Cartesian grid by GROG |
| {obj}`~bartorch.tools.igrog` | Non-Cartesian samples moved onto the grid by closed-form GRAPPA kernels (iGROG) |
| {obj}`~bartorch.tools.GriddedSamples` | What `igrog` returns: the moved samples, their grid indices and sources, and their noise gains |
| {obj}`~bartorch.tools.psf` | Point spread function of a trajectory |
| {obj}`~bartorch.tools.wavepsf` | Wave-CAIPI point spread function in hybrid space |
| {obj}`~bartorch.tools.estdims` | Image dimensions implied by a non-Cartesian trajectory |
| {obj}`~bartorch.tools.estdelay` | Gradient-delay estimation from radial data |
| {obj}`~bartorch.tools.trajcor` | Gradient-delay correction of a trajectory |
| {obj}`~bartorch.tools.rmfreq` | Removal of an angle-dependent frequency from radial data |
| {obj}`~bartorch.tools.bin` | Binning of data by labels, including respiratory and cardiac quadrature binning |
| {obj}`~bartorch.tools.ssa` | Singular spectrum analysis (SSA-FARY) of a time series |

## Coil calibration and compression

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.ecalib` | Sensitivities by ESPIRiT (wrapped) |
| {obj}`~bartorch.tools.caldir` | Sensitivities directly from the low-resolution k-space centre (wrapped) |
| {obj}`~bartorch.tools.calmat` | Calibration matrix of the k-space centre |
| {obj}`~bartorch.tools.ecaltwo` | Second stage of ESPIRiT calibration |
| {obj}`~bartorch.tools.walsh` | Packed coil covariance (upper triangle), for use with {obj}`~bartorch.tools.ecaltwo` |
| {obj}`~bartorch.tools.spirit_kernel` | SPIRiT kernel fitted on a calibration region |
| {obj}`~bartorch.tools.spirit_weights` | Image-domain coil mixing of a SPIRiT kernel on a grid |
| {obj}`~bartorch.tools.grappa_kernel` | GRAPPA kernels filling the samples a periodic Cartesian lattice (regular or CAIPI) skips |
| {obj}`~bartorch.tools.lattice_cell` | The sampling cell of one lattice period of a Cartesian pattern, for GRAPPA |
| {obj}`~bartorch.tools.grappa` | Lattice-undersampled k-space filled by GRAPPA kernels |
| {obj}`~bartorch.tools.slice_grappa_kernel` | Split-slice GRAPPA kernels, with the leak block, for blipped-CAIPI multiband k-space |
| {obj}`~bartorch.tools.slice_grappa` | Bands separated from collapsed multiband k-space by split-slice GRAPPA kernels |
| {obj}`~bartorch.tools.nlinv` | Image and sensitivities jointly by nonlinear inversion (wrapped) |
| {obj}`~bartorch.tools.ncalib` | Sensitivities from non-Cartesian data by nonlinear inversion (ENLIVE) |
| {obj}`~bartorch.tools.cc` | Coil compression matrix (SVD, geometric or ESPIRiT) |
| {obj}`~bartorch.tools.ccapply` | Application of a coil compression matrix |
| {obj}`~bartorch.tools.ccapply_readout` | One streamed readout projected onto the virtual channels of an SVD compression matrix |
| {obj}`~bartorch.tools.ccregrid` | A geometric compression estimated on one readout grid, interpolated to the positions of another and re-orthonormalised |
| {obj}`~bartorch.tools.rovir` | Coil compression by region-optimized virtual coils (ROVir) |
| {obj}`~bartorch.tools.rovir_fov` | ROVir from non-Cartesian samples, rejecting what lies outside the field of view, then SVD to the virtual coils |
| {obj}`~bartorch.tools.whiten` | Noise prewhitening from a noise measurement, optionally returning the whitening matrix and the noise covariance (wrapped) |
| {obj}`~bartorch.tools.estvar` | Noise variance of white Gaussian noise |
| {obj}`~bartorch.tools.phasepole` | Detection of phase poles in sensitivities |

## Preprocessing, registration and metrics

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.fovshift` | Field-of-view shift of k-space by a linear phase (wrapped) |
| {obj}`~bartorch.tools.homodyne` | Homodyne partial-Fourier reconstruction of asymmetrically sampled k-space |
| {obj}`~bartorch.tools.morphop` | Erosion, dilation, opening, closing, skeleton or labelling of a binary mask |
| {obj}`~bartorch.tools.affine_transform` | Resampling on an affinely mapped grid (wrapped) |
| {obj}`~bartorch.tools.warp` | Resampling through a displacement field (wrapped) |
| {obj}`~bartorch.tools.register_affine` | Affine registration by mutual information (wrapped) |
| {obj}`~bartorch.tools.register_nonrigid` | Non-rigid registration by greedy SyN or TV-L1 optical flow (wrapped) |
| {obj}`~bartorch.tools.estimate_shift` | Sub-voxel translation from the phase of the cross-spectrum (wrapped) |
| {obj}`~bartorch.tools.nrmse` | Normalized root-mean-square error, optionally after least-squares scaling (wrapped) |
| {obj}`~bartorch.tools.mse` | Mean squared error (wrapped) |
| {obj}`~bartorch.tools.psnr` | Peak signal-to-noise ratio of the magnitudes (wrapped) |
| {obj}`~bartorch.tools.ssim` | Structural similarity of the magnitudes (wrapped) |
| {obj}`~bartorch.tools.roi_stat` | Statistic over a region of interest (wrapped) |

## Low-rank completion

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.sake` | SAKE: low-rank matrix completion of k-space |
| {obj}`~bartorch.tools.lrmatrix` | Multi-scale low-rank matrix completion |

## Corrections

Corrections applied to data or images outside the reconstruction.  Bias field
and gradient nonlinearity correction resample with SimpleITK, and spiral deblurring uses Triton on a
CUDA device when it is installed.  Susceptibility correction runs PyHySCO,
which is GPL-3.0-only, is not distributed with bartorch and is imported only
when {obj}`~bartorch.tools.correct_susceptibility` is called
(`pip install 'bartorch[pyhysco]'`).

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.epi_ramp_operator` | Band-limited resampling of a ramp-sampled EPI readout onto a uniform grid |
| {obj}`~bartorch.tools.estimate_epi_phase` | Odd/even phase of an EPI readout, fitted to a three-line navigator |
| {obj}`~bartorch.tools.estimate_epi_echo_phase` | Odd/even phase of every echo of an EPI train, fitted to a blip-free reference train |
| {obj}`~bartorch.tools.correct_lines` | Reversal of EPI lines into forward readout order, with the odd/even phase removed |
| {obj}`~bartorch.tools.shot_encoding` | MUSE encoding of a segmented acquisition, each shot's lines read from the image times that shot's phase |
| {obj}`~bartorch.tools.shot_phase_basis` | Legendre products per partition that a shot's phase is fitted on |
| {obj}`~bartorch.tools.estimate_shot_phases` | Smooth phase each shot of a segmented acquisition adds, fitted by damped Gauss-Newton against an image |
| {obj}`~bartorch.tools.shot_residual` | Data residual of an image under given shot phases |
| {obj}`~bartorch.tools.bias_field_correct` | Receive-field (bias) correction by N4 |
| {obj}`~bartorch.tools.reslice` | Resampling of an image onto another prescription's grid from header geometry |
| {obj}`~bartorch.tools.GradientCoefficients` | Spherical-harmonic coefficient table of a gradient coil |
| {obj}`~bartorch.tools.CoefficientAccessor` | Protocol for a coefficient table that is not a file |
| {obj}`~bartorch.tools.Gradunwarp` | Gradient nonlinearity correction of images from a coefficient table |
| {obj}`~bartorch.tools.field_map_from_phase` | Off-resonance field map from the phase of single-echo coil images |
| {obj}`~bartorch.tools.laplacian_unwrap` | Spatial phase unwrapping by the Laplacian method |
| {obj}`~bartorch.tools.romeo_unwrap` | Spatial phase unwrapping by ROMEO's quality-guided region growing, with its reliability |
| {obj}`~bartorch.tools.ReadoutTiming` | Readout time of a spiral arm as a function of k-space radius |
| {obj}`~bartorch.tools.SpiralTransfer` | Low-rank factorization of the off-resonance transfer of a spiral readout |
| {obj}`~bartorch.tools.fit_transfer` | Fit of a {obj}`~bartorch.tools.SpiralTransfer` to a readout's time map |
| {obj}`~bartorch.tools.deblur` | Off-resonance deblurring of a spiral image |
| {obj}`~bartorch.tools.correct_susceptibility` | Susceptibility distortion correction from a reversed phase-encoding pair, by PyHySCO |
| {obj}`~bartorch.tools.apply_susceptibility` | An image corrected with a known displacement field, by PyHySCO's model, so one field estimated per slice serves every image of it |
| {obj}`~bartorch.tools.SusceptibilityCorrection` | Corrected pair and displacement field from {obj}`~bartorch.tools.correct_susceptibility` |

## Rigid motion

### From navigators

Plane reconstruction by the non-uniform transform of this package, rigid
registration by SimpleITK, and a
constant-velocity extended Kalman filter over the registered poses.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.reconstruct_navigator` | Magnitude images of a navigator's planes by density-compensated adjoint NUFFT |
| {obj}`~bartorch.tools.RigidRegistration` | Multi-resolution rigid registration of magnitude images |
| {obj}`~bartorch.tools.RigidMotionEstimate` | 2D or 3D rigid transform with its covariance |
| {obj}`~bartorch.tools.RigidMotionEKF` | Constant-velocity extended Kalman filter over registered rigid poses |
| {obj}`~bartorch.tools.NavigatorMotionTracker` | Six-degree-of-freedom pose from a navigator's 2D planes, filtered over time |

### Between shots

The shots of a segmented 3D Cartesian acquisition, each read with the object
in its own rigid pose, two encodings of them, and those poses fitted to the
data against an image.  `rigid_encoding` moves the coil sensitivities with the
object and reads the shots' samples through the non-uniform transform; its
normal is that of the transform over every shot's samples, the shifts
cancelling in it.  `toeplitz=True` applies it as a convolution with their
point spread function, and `toeplitz=None` does so where the octet Toeplitz
kernels apply it; the transforms are the default, since only a solve that
iterates the normal pays back the function's build.  With the kernels the
function is made once for a set of poses, and the transforms are planned at
the function's accuracy so that a solve's right-hand side matches its normal.
The pose fits chain its two transforms.  `ShotSense`
keeps the sensitivities fixed, as a receive array fixed to the scanner does,
and moves the image by Fourier shears ({obj}`~bartorch.linop.RigidTransform`):
what does not change from volume to volume is built once, and each volume's
poses are added by `ShotSense.posed`.  Each shot is transformed along `y` onto
its own rows only, so its normal costs in proportion to the rows it reads.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.rigid_encoding` | SENSE encoding of a segmented 3D acquisition whose shots each see the object in its own rigid pose |
| {obj}`~bartorch.tools.ShotSense` | The same with the sensitivities fixed, built once at rest and posed volume by volume by `posed` |
| {obj}`~bartorch.tools.estimate_rigid_motion` | Rigid pose of each shot relative to the first, fitted by Levenberg-Marquardt with a closed-form Jacobian |
| {obj}`~bartorch.tools.estimate_shot_poses` | Rigid pose of each shot against a reference image, fitted shot by shot with a closed-form Jacobian |
| {obj}`~bartorch.tools.RigidMotionFit` | What `estimate_rigid_motion` returns: rotations, shifts, the fitted image and its residual |
| {obj}`~bartorch.tools.ShotPoseFit` | What `estimate_shot_poses` returns: rotations, shifts and the residual |
