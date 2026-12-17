:orphan:

API object index
================

Every documented object, by module.  The pages of the API reference list
the same objects in tables; this page generates the page of each.

bartorch
--------

.. currentmodule:: bartorch

.. autosummary::
   :toctree: generated
   :nosignatures:

   fft
   ifft
   fftshift
   fftmod
   nufft
   nufft_adjoint
   estimate_density
   hann_window
   fermi_window
   gaussian_window
   apodize
   lowpass
   band_limit
   remove_readout_oversampling
   fwt
   iwt
   soft_thresh
   hard_thresh
   resize
   flip
   circshift
   conv
   median_filter
   moving_average
   normalize
   mip
   unwrap
   casorati
   rss
   interpolate
   maps_to_kernels
   kernels_to_maps
   BartError
   set_num_threads
   set_debug_level
   get_debug_level
   cuda_available
   set_cuda_streams
   use_cuda_memcache
   empty_cuda_memcache
   bart_version
   show_config

bartorch.linop
--------------

.. currentmodule:: bartorch.linop

.. autosummary::
   :toctree: generated
   :nosignatures:

   CartesianSense
   NoncartesianSense
   WaveSense
   FieldCorrected
   wave_psf
   wave_calibrate
   LinearOperator
   Identity
   Zero
   Diagonal
   ComponentDiagonal
   Conj
   Real
   FFT
   NUFFT
   Sampling
   MultiplySum
   Matrix
   Convolve
   Gradient
   Sobolev
   Grappa
   SliceGrappa
   spirit_consistency
   concatenate
   stack
   hstack
   block_diag
   block
   Reshape
   Transpose
   Permute
   Flip
   Roll
   RigidTransform
   Pad
   Resize
   Extract
   Hankel
   Sum
   ScaledSum
   Mean
   Repeat

bartorch.nlop
-------------

.. currentmodule:: bartorch.nlop

.. autosummary::
   :toctree: generated
   :nosignatures:

   NonlinearOperator
   TorchOperator
   NonlinearSense
   CartesianNlinv
   NoncartesianNlinv
   CoilSense
   SignalModel
   BlochSignalModel
   Multiply
   Divide
   LinearCombination
   Constant
   Exp
   Log
   Sqrt
   Power
   Add
   Inverse
   Abs
   SmoothMagnitude
   UnitPhase
   SumOfSquares
   RootSumOfSquares
   irgnm
   IRGNMBlock

bartorch.optim
--------------

.. currentmodule:: bartorch.optim

.. autosummary::
   :toctree: generated
   :nosignatures:

   cg
   cg_normal
   ist
   fista
   admm
   pridu
   pocs
   Tikhonov
   ISTBlock
   FISTABlock
   ADMMBlock
   PRIDUBlock
   POCSBlock
   FixedPoint
   maxeigen
   mean_diagonal
   data_scaling

bartorch.priors
---------------

.. currentmodule:: bartorch.priors

.. autosummary::
   :toctree: generated
   :nosignatures:

   L1
   Wavelet
   LocallyLowRank
   L2
   NonNegative
   TotalVariation
   FourierL1
   Laplace
   ImaginaryL1
   ImaginaryL2
   TotalGeneralizedVariation
   InfimalConvolutionTV
   InfimalConvolutionTGV
   Regularizer
   ImplicitPrior
   rof
   tgv
   nlmeans

bartorch.learning
-----------------

.. currentmodule:: bartorch.learning

.. autosummary::
   :toctree: generated
   :nosignatures:

   UNet
   ComplexNet
   Patchwise
   NeighborhoodAttention3d
   neighborhood_attention3d
   group_norm_silu
   Unrolled
   split
   moments
   calibrate
   as_real
   as_complex
   Reconstruction
   RandomGain

bartorch.apps
-------------

.. currentmodule:: bartorch.apps

.. autosummary::
   :toctree: generated
   :nosignatures:

   pics
   nlinv_pics
   nlinv_maps
   partial_fourier
   partial_fourier_range
   partial_fourier_phase
   pocsense
   SenseUnfolding
   mobafit
   moba

bartorch.tools
--------------

.. currentmodule:: bartorch.tools

.. autosummary::
   :toctree: generated
   :nosignatures:

   phantom
   coils
   fakeksp
   noise
   traj
   grid
   pattern
   poisson
   upat
   raga
   grog
   igrog
   GriddedSamples
   psf
   wavepsf
   estdims
   estdelay
   trajcor
   rmfreq
   bin
   ssa
   ecalib
   caldir
   calmat
   ecaltwo
   walsh
   spirit_kernel
   spirit_weights
   grappa_kernel
   lattice_cell
   grappa
   slice_grappa_kernel
   slice_grappa
   nlinv
   ncalib
   cc
   ccapply
   ccapply_readout
   ccregrid
   rovir
   rovir_fov
   whiten
   estvar
   phasepole
   fovshift
   homodyne
   morphop
   affine_transform
   warp
   register_affine
   register_nonrigid
   estimate_shift
   nrmse
   mse
   psnr
   ssim
   roi_stat
   sake
   lrmatrix

bartorch.correct
----------------

.. currentmodule:: bartorch.correct

.. autosummary::
   :toctree: generated
   :nosignatures:

   epi_ramp_operator
   estimate_epi_phase
   estimate_epi_echo_phase
   correct_lines
   shot_encoding
   shot_phase_basis
   estimate_shot_phases
   shot_residual
   bias_field_correct
   reslice
   GradientCoefficients
   CoefficientAccessor
   Gradunwarp
   field_map_from_phase
   laplacian_unwrap
   romeo_unwrap
   ReadoutTiming
   SpiralTransfer
   fit_transfer
   deblur
   correct_susceptibility
   apply_susceptibility
   SusceptibilityCorrection

bartorch.motion
---------------

.. currentmodule:: bartorch.motion

.. autosummary::
   :toctree: generated
   :nosignatures:

   reconstruct_navigator
   RigidRegistration
   RigidMotionEstimate
   RigidMotionEKF
   NavigatorMotionTracker
   rigid_encoding
   ShotSense
   estimate_rigid_motion
   estimate_shot_poses
   RigidMotionFit
   ShotPoseFit

bartorch.io
-----------

.. currentmodule:: bartorch.io

.. autosummary::
   :toctree: generated
   :nosignatures:

   read_mrd
   MrdRaw
   read_mrd_stream
   read_dicom
   Images
   to_dicom
   write_dicom
   read_nifti
   write_nifti
   read_series
   Series
   Acquisition
   readcfl
   writecfl

bartorch.cli
------------

.. currentmodule:: bartorch.cli

.. autosummary::
   :toctree: generated
   :nosignatures:

   main

bartorch.interop
----------------

.. currentmodule:: bartorch.interop

.. autosummary::
   :toctree: generated
   :nosignatures:

   to_deepinv

