:orphan:

Gallery source pages
====================

The pages sphinx-gallery generates from the example scripts. The documentation
presents them through :doc:`/examples/index` and the Course and Tours pages
under it.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>

Basics
------

The first two lessons introduce BART tensor conventions and command wrappers, then reconstruct undersampled Cartesian data by coil compression, ESPIRiT sensitivity estimation and regularized SENSE. :doc:`/explanations/encoding` derives the signal model, and :doc:`/explanations/data-layout` defines the array conventions.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="bartorch embeds BART in the Python process. Its command wrappers accept PyTorch tensors instead of passing arrays through CFL files and invoking a separate executable. This lesson introduces the layout of MRI data, centred Fourier transforms and their normalization, and the correspondence between a Python call and a BART command line.">

.. only:: html

  .. image:: /auto_examples/01-basics/images/thumb/sphx_glr_01-tensors-and-commands_thumb.png
    :alt:

  :doc:`/auto_examples/01-basics/01-tensors-and-commands`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">1. Your data as tensors</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This lesson extends the tensor and Fourier conventions of lesson 1 to an undersampled Cartesian acquisition. You will compress the receive channels, estimate coil sensitivity maps, and reconstruct using SENSE with and without explicit regularization.">

.. only:: html

  .. image:: /auto_examples/01-basics/images/thumb/sphx_glr_02-from-kspace-to-image_thumb.png
    :alt:

  :doc:`/auto_examples/01-basics/02-from-kspace-to-image`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">2. From k-space to an image</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Parallel imaging
----------------

Sensitivity-map quality affects SENSE reconstruction. Lesson 3 compares direct calibration, ESPIRiT and nonlinear inversion. Lesson 4 estimates the image and sensitivities jointly when separate calibration is unreliable. Prewhiten correlated receive noise first; see :doc:`/auto_examples/07-tours/08-noise-prewhitening`. :doc:`/explanations/encoding` and :doc:`/explanations/nonlinear` provide the background.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 2 estimated coil sensitivity maps from the autocalibration region. This lesson compares multiple calibration methods and shows how sensitivity-map accuracy affects the reconstruction. The SENSE [#sense]_ model is">

.. only:: html

  .. image:: /auto_examples/02-parallel-imaging/images/thumb/sphx_glr_01-coil-calibration_thumb.png
    :alt:

  :doc:`/auto_examples/02-parallel-imaging/01-coil-calibration`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">3. Coil sensitivities</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 3 compared separate calibration methods as the autocalibration region became smaller. Here the central region contains only six lines; instead of estimating maps separately, you reconstruct the image and coil sensitivities jointly.">

.. only:: html

  .. image:: /auto_examples/02-parallel-imaging/images/thumb/sphx_glr_02-nonlinear-inversion_thumb.png
    :alt:

  :doc:`/auto_examples/02-parallel-imaging/02-nonlinear-inversion`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">4. Joint reconstruction of image and sensitivity maps</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Regularization
--------------

Regularization stabilizes poorly conditioned parallel-imaging reconstruction by incorporating prior information about the image. Lesson 5 builds a reconstruction from an encoding, a regularizer and a solver; lesson 6 compares Tikhonov, wavelet and total-variation penalties and evaluates the effect of their weights.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A reconstruction consists of an encoding operator, regularization terms and a numerical solver. bartorch.apps.pics assembles these components; this lesson reconstructs the same data with the individual operators and a solver, checks the adjoint, and introduces a Python-defined operator and automatic differentiation. This approach supports custom encoding models, outer optimization loops and learned reconstruction.">

.. only:: html

  .. image:: /auto_examples/03-regularization/images/thumb/sphx_glr_01-operators-and-solvers_thumb.png
    :alt:

  :doc:`/auto_examples/03-regularization/01-operators-and-solvers`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">5. Custom encoding and solver</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 2 introduced wavelet-regularized SENSE. This lesson compares three regularizers on the same undersampled, noisy data and varies their weights before combining two terms.">

.. only:: html

  .. image:: /auto_examples/03-regularization/images/thumb/sphx_glr_02-regularized-reconstruction_thumb.png
    :alt:

  :doc:`/auto_examples/03-regularization/02-regularized-reconstruction`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">6. Choosing a regularizer</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Non-Cartesian imaging
---------------------

Lesson 7 introduces radial and spiral sampling, the non-uniform FFT, density compensation and point spread functions. Lesson 8 reconstructs undersampled golden-angle radial data with sensitivity maps estimated from the acquisition. :doc:`/auto_examples/08-workflows/01-dynamic-golden-angle` extends the approach to a dynamic series; :doc:`/explanations/non-cartesian` defines the transform and numerical conventions.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Cartesian reconstruction uses the FFT to evaluate the Fourier transform on a regular k-space grid. Radial and spiral trajectories sample other locations, requiring a non-uniform Fourier transform. In this lesson you compare radial and spiral trajectories, approximate inversion by density-compensated adjoint reconstruction, and evaluate the point spread function.">

.. only:: html

  .. image:: /auto_examples/04-non-cartesian/images/thumb/sphx_glr_01-trajectories-and-transforms_thumb.png
    :alt:

  :doc:`/auto_examples/04-non-cartesian/01-trajectories-and-transforms`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">7. Basics of non-Cartesian imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 7 demonstrated the aliasing and sampling-density variation of radial trajectories. Here you reconstruct multichannel undersampled golden-angle radial data: estimate the coil sensitivity maps, compare density-compensated adjoint reconstruction with CG-SENSE and TV-regularized SENSE, and verify the corresponding operator-based solution.">

.. only:: html

  .. image:: /auto_examples/04-non-cartesian/images/thumb/sphx_glr_02-radial-sense_thumb.png
    :alt:

  :doc:`/auto_examples/04-non-cartesian/02-radial-sense`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">8. Radial SENSE</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Model-based reconstruction
--------------------------

Lesson 9 compares voxelwise fitting of reconstructed echo images with model-based :math:`T_2` mapping directly from multi-echo k-space. :doc:`/auto_examples/08-workflows/02-subspace-t1-mapping` demonstrates subspace reconstruction, and :doc:`/auto_examples/08-workflows/03-maps-from-scanner-images` fits measured image data. :doc:`/explanations/nonlinear` explains nonlinear parameter estimation.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="This lesson combines the nonlinear optimization of lesson 4 with the undersampled MRI encoding of earlier lessons. You estimate a T_2 map from simulated multi-echo spin-echo data by two methods: reconstruct all echo images then fit each voxel, or fit the signal model directly to k-space.">

.. only:: html

  .. image:: /auto_examples/05-model-based/images/thumb/sphx_glr_01-quantitative-models_thumb.png
    :alt:

  :doc:`/auto_examples/05-model-based/01-quantitative-models`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">9. Nonlinear inversion for T2 mapping</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Learned regularization
----------------------

Learned reconstruction combines a physical encoding model and data consistency with a trainable prior. Lesson 10 uses a pretrained denoiser in ADMM and FISTA. Lesson 11 trains an unrolled ADMM network end to end. More advanced examples are included in the :doc:`/examples/tours`; :doc:`/explanations/learned-reconstruction` explains the computational framework.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Instead of specifying an explicit penalty such as total variation, plug-and-play reconstruction uses a trained image denoiser within an iterative algorithm. In this lesson you compare a pretrained denoiser in ADMM and FISTA with conventional total-variation regularization.">

.. only:: html

  .. image:: /auto_examples/06-learning/images/thumb/sphx_glr_01-plug-and-play_thumb.png
    :alt:

  :doc:`/auto_examples/06-learning/01-plug-and-play`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">10. Plug-and-play reconstruction</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lesson 10 used a pretrained denoiser in an iterative reconstruction. Here you train the denoiser end to end by unrolling a fixed number of ADMM iterations and minimizing reconstruction error against fully sampled images.">

.. only:: html

  .. image:: /auto_examples/06-learning/images/thumb/sphx_glr_02-modl-with-admm_thumb.png
    :alt:

  :doc:`/auto_examples/06-learning/02-modl-with-admm`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">11. Training an unrolled network</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: acquisition and corrections
----------------------------------

These examples cover correction of acquisition artifacts, parallel imaging,
partial Fourier, phase unwrapping, and specialized encodings. Most use
simulated data with a known reference; the EPI susceptibility example uses
measured data and compares the estimated displacement with an independent
field map.

- Readout oversampling removal and k-space apodization.
- EPI Nyquist ghost correction and ramp-sampling resampling.
- N4 bias-field correction and gradient-nonlinearity correction.
- Off-resonance correction of spiral imaging.
- Rigid motion estimation from navigator planes.
- Susceptibility distortion correction of reversed-polarity EPI.
- Noise prewhitening, parallel imaging and partial Fourier.
- Phase unwrapping, iGROG, wave encoding and multi-shot phase correction.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare image-domain removal of readout oversampling with k-space truncation, then quantify the trade-off between Gibbs ringing and spatial resolution for Fermi and Hann apodization windows.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_01-readout-oversampling-and-apodization_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/01-readout-oversampling-and-apodization`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Readout oversampling and apodization</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Correct two artifacts of echo-planar imaging (EPI): the Nyquist ghost caused by phase differences between lines acquired with opposite readout polarity, and the nonuniform readout sampling produced by sampling along the gradient ramps. The first example estimates a phase correction from a simulated three-line navigator; the second constructs a resampling operator for a known readout trajectory.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_02-epi-ghost-and-ramp-sampling_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/02-epi-ghost-and-ramp-sampling`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">EPI Nyquist ghost and ramp sampling</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate the receive bias field of a root-sum-of-squares (RSS) MR image using N4 [#tustison]_ through bartorch.correct.bias_field_correct. A simulated head image and receive array provide a reference image and known bias field for measuring the effects of the mask, downsampling and field strength on the correction.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_03-bias-field_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/03-bias-field`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Receive bias field</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Correct the geometric warping and intensity modulation produced by nonlinear gradient fields. The example uses a synthetic spherical-harmonic description of a gradient coil [#janke]_ and a coronal grid phantom acquired over a 450 mm FOV; no proprietary gradient coefficients are required.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_04-gradient-nonlinearity_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/04-gradient-nonlinearity`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Gradient nonlinearity</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare multifrequency interpolation (MFI) with model-based time-segmented reconstruction for correcting off-resonance blurring in a simulated interleaved spiral acquisition. A known 3 T field map permits direct comparison with corresponding on-resonance reconstructions.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_05-spiral-deblurring_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/05-spiral-deblurring`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Off-resonance correction of spiral imaging</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate the rigid head pose from three low-resolution radial navigator planes acquired orthogonally to one another. A simulated motion trajectory provides ground truth for comparing pose estimates before and after Kalman filtering.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_06-navigator-motion_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/06-navigator-motion`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Rigid head motion from navigators</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate and correct EPI distortion using a pair of gradient-echo EPI series acquired with opposite phase-encoding polarity [#ds001600]_. The BIDS sidecars and NIfTI geometry specify the phase-encoding axis and bandwidth per pixel. Compare the corrected images with each other, and the estimated displacement field with an independently acquired gradient-echo field map.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_07-epi-susceptibility-distortion_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/07-epi-susceptibility-distortion`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Susceptibility distortion in EPI</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Measure the effect of receive-channel noise prewhitening on Cartesian SENSE reconstruction using a simulated correlated complex Gaussian noise model. Estimate the covariance from a noise-only acquisition and compare voxel-wise SNR through repeated noisy reconstructions (pseudo-replicas [#robson]_).">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_08-noise-prewhitening_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/08-noise-prewhitening`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Noise prewhitening</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare GRAPPA [#grappa]_, SPIRiT [#spirit]_, POCSENSE [#pocsense]_ and iterative SENSE on simulated accelerated Cartesian data. GRAPPA and SPIRiT use kernels fitted to multicoil calibration k-space rather than explicit sensitivity maps. POCSENSE and SENSE use maps estimated by ESPIRiT. In addition, compare the noniterative SENSE solution on a strictly periodic sampling lattice.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_09-grappa-and-spirit_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/09-grappa-and-spirit`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">GRAPPA, SPIRiT, POCSENSE and SENSE unfolding</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Reconstruct partial-Fourier data using homodyne detection [#noll]_ and projection onto convex sets (POCS) [#haacke]_. A real image has conjugate-symmetric k-space; for a complex MR image, a low-resolution phase estimate from the symmetric central lines provides an additional constraint. This example compares both methods with zero filling and with POCS using the known simulated phase.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_10-partial-fourier_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/10-partial-fourier`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Partial Fourier: homodyne and POCS</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare Laplacian phase unwrapping [#schofield]_ with ROMEO [#romeo]_ on a simulated field distribution. With echo time \mathrm{TE}, the off-resonance phase under the adopted convention is \phi=2\pi f\mathrm{TE}, where f is the frequency in Hz and TE is in seconds. The measured phase is known modulo 2\pi, so spatial or additional temporal information is needed to estimate the unwrapped phase.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_11-phase-unwrapping_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/11-phase-unwrapping`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Phase unwrapping</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare radial SENSE reconstruction using a NUFFT with a Cartesian SENSE reconstruction after implicit GRAPPA operator gridding (iGROG). GROG [#seiberlich]_ uses multicoil correlations to shift nonuniform samples onto the Cartesian grid. The iGROG variant [#igrog]_ computes interpolation coefficients from the source sample displacements and a Cartesian calibration region. After gridding, Cartesian operators can evaluate the normal operator directly on the image grid.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_12-radial-on-the-grid_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/12-radial-on-the-grid`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Radial samples on the Cartesian grid</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare Cartesian SENSE with its wave-encoded counterpart for fourfold undersampling. Oscillating phase-encoding gradients introduce a position-dependent point spread function along the readout, helping the encoding distinguish otherwise aliased voxels. Wave-CAIPI combines this principle with three-dimensional controlled aliasing [#bilgic]_.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_13-wave-encoding_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/13-wave-encoding`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Wave encoding</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate relative shot phases and reconstruct a common image from a two-shot segmented Cartesian acquisition, as in MUSE [#muse]_. Shot-dependent phase variations, such as those caused by motion during diffusion encoding, produce inconsistent k-space and ghosting even when the combined pattern samples the entire grid.">

.. only:: html

  .. image:: /auto_examples/07-tours/images/thumb/sphx_glr_14-multi-shot-phase_thumb.png
    :alt:

  :doc:`/auto_examples/07-tours/14-multi-shot-phase`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Multi-shot phase correction</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: dynamic and quantitative workflows
-----------------------------------------

These examples reconstruct time-resolved MRI and estimate quantitative
relaxation maps from simulated acquisitions.

- Golden-angle radial reconstruction with temporal total variation.
- Subspace reconstruction and dictionary matching for :math:`T_1` mapping.
- Image-domain :math:`T_2` fitting from DICOM magnitude images.

:doc:`/explanations/non-cartesian` and :doc:`/explanations/nonlinear` give
the background.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Reconstruct a simulated dynamic contrast-enhanced series from one continuous golden-angle radial acquisition. Group consecutive spokes into frames, then compare independent density-compensated adjoint reconstructions with joint reconstruction regularized by temporal total variation (GRASP [#feng]_).">

.. only:: html

  .. image:: /auto_examples/08-workflows/images/thumb/sphx_glr_01-dynamic-golden-angle_thumb.png
    :alt:

  :doc:`/auto_examples/08-workflows/01-dynamic-golden-angle`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Dynamic golden-angle radial MRI</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate T1 from a simulated rapid inversion-recovery experiment with one radial spoke per gradient echo. The spoiled gradient-echo train produces a family of recovery curves that can be approximated by a low-rank temporal basis [#tamir]_. Reconstruct the coefficient maps rather than four hundred separate frames:">

.. only:: html

  .. image:: /auto_examples/08-workflows/images/thumb/sphx_glr_02-subspace-t1-mapping_thumb.png
    :alt:

  :doc:`/auto_examples/08-workflows/02-subspace-t1-mapping`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Subspace-constrained T1 mapping</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Fit voxel-wise T2 from a simulated multi-echo DICOM export, then save the map as a derived DICOM series and a NIfTI volume. This illustrates the workflow for images exported by a scanner when raw k-space is unavailable.">

.. only:: html

  .. image:: /auto_examples/08-workflows/images/thumb/sphx_glr_03-maps-from-scanner-images_thumb.png
    :alt:

  :doc:`/auto_examples/08-workflows/03-maps-from-scanner-images`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Parameter maps from scanner images</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>

Tours: learning workflows
-------------------------

These examples extend the learning lessons to network training, inference
and evaluation of reconstruction variability.

- Patchwise inference for complex multi-contrast volumes.
- Staged training of unrolled reconstruction networks.
- Self-supervised learning from undersampled k-space.
- Plug-and-play reconstruction with scheduled denoising strength.
- Empirical calibration and evaluation of reconstruction intervals.

:doc:`/explanations/learned-reconstruction` describes the integration
of learned models into reconstruction.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Train a 3D denoising network for multi-contrast complex MR volumes. Evaluate the trained network on a different simulated subject using whole-volume and patchwise inference. Compare the magnitude and spatial distribution of residual errors at patch boundaries.">

.. only:: html

  .. image:: /auto_examples/09-learning-workflows/images/thumb/sphx_glr_01-networks-for-complex-volumes_thumb.png
    :alt:

  :doc:`/auto_examples/09-learning-workflows/01-networks-for-complex-volumes`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Networks for complex volumes</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Train a four-iteration unrolled reconstruction network for simulated accelerated Cartesian SENSE with staged training [#urman]_. Each iteration applies a data-fidelity gradient step followed by an iteration-conditioned convolutional network:">

.. only:: html

  .. image:: /auto_examples/09-learning-workflows/images/thumb/sphx_glr_02-staged-training_thumb.png
    :alt:

  :doc:`/auto_examples/09-learning-workflows/02-staged-training`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Staged training of an unrolled network</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Train an unrolled SENSE network from undersampled k-space without using fully sampled targets. Self-supervised learning via data undersampling (SSDU) [#ssdu]_ splits the acquired phase encodes \Omega into disjoint reconstruction and loss subsets \Theta and \Lambda. The latter defines a held-out k-space prediction loss:">

.. only:: html

  .. image:: /auto_examples/09-learning-workflows/images/thumb/sphx_glr_03-self-supervised-training_thumb.png
    :alt:

  :doc:`/auto_examples/09-learning-workflows/03-self-supervised-training`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Training without a reference</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Train a noise-conditioned image denoiser and use it in plug-and-play ADMM reconstruction [#pnp]_. Compare fixed denoising strengths with a schedule that decreases the strength over iterations, and apply the same denoiser to a different undersampling pattern without retraining.">

.. only:: html

  .. image:: /auto_examples/09-learning-workflows/images/thumb/sphx_glr_04-annealed-plug-and-play_thumb.png
    :alt:

  :doc:`/auto_examples/09-learning-workflows/04-annealed-plug-and-play`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Annealed plug-and-play</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Estimate the variability of an unrolled reconstruction under Monte Carlo dropout [#gal]_ and random subsampling of its measured k-space. Calibrate these two variability measures against known reference images using an empirical conformal-style score quantile [#angelopoulos]_ and evaluate coverage on separate slices.">

.. only:: html

  .. image:: /auto_examples/09-learning-workflows/images/thumb/sphx_glr_05-uncertainty_thumb.png
    :alt:

  :doc:`/auto_examples/09-learning-workflows/05-uncertainty`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Uncertainty estimation</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:
   :includehidden:


   /auto_examples/01-basics/index.rst
   /auto_examples/02-parallel-imaging/index.rst
   /auto_examples/03-regularization/index.rst
   /auto_examples/04-non-cartesian/index.rst
   /auto_examples/05-model-based/index.rst
   /auto_examples/06-learning/index.rst
   /auto_examples/07-tours/index.rst
   /auto_examples/08-workflows/index.rst
   /auto_examples/09-learning-workflows/index.rst



.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
