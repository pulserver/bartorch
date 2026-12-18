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
   conv
   unwrap
   casorati
   rss
   interpolate
   maps_to_kernels
   kernels_to_maps
   flip
   circshift
   median_filter
   moving_average
   normalize
   mip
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
   ShotSense
   WaveSense
   FieldCorrected
   Grappa
   SliceGrappa
   SPIRiT
   RigidTransform
   WaveCalibration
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
   RampResampling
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
   PartialFourier
   partial_fourier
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

   EpiPhaseCorrection
   ShotPhaseModel
   BiasFieldCorrection
   Gradunwarp
   GradientCoefficients
   CoefficientAccessor
   field_map_from_phase
   laplacian_unwrap
   romeo_unwrap
   SpiralTransfer
   ReadoutTiming
   SusceptibilityCorrection
   reconstruct_navigator
   RigidRegistration
   RigidMotionEKF
   NavigatorMotionTracker
   RigidMotionEstimate
   estimate_rigid_motion
   estimate_shot_poses
   RigidMotionFit
   ShotPoseFit
   ecalib
   caldir
   nlinv
   ncalib
   CoilCompression
   ROViR
   NoiseWhitening
   estvar
   calmat
   ecaltwo
   walsh
   phasepole
   coils
   fakeksp
   noise
   grid
   poisson
   upat
   raga
   morphop
   reslice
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
   grog
   iGROG
   GriddedSamples
   sake
   lrmatrix
   pattern
   estdims
   psf
   estdelay
   trajcor
   rmfreq
   fovshift
   bin
   ssa
   phantom
   traj

bartorch.io
-----------

.. currentmodule:: bartorch.io

.. autosummary::
   :toctree: generated
   :nosignatures:

   read_mrd
   read_mrd_stream
   MrdRaw
   read_dicom
   read_nifti
   read_series
   to_dicom
   write_dicom
   write_nifti
   Images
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

