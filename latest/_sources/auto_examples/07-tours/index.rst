

.. _sphx_glr_auto_examples_07-tours:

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


.. toctree::
   :hidden:

   /auto_examples/07-tours/01-readout-oversampling-and-apodization
   /auto_examples/07-tours/02-epi-ghost-and-ramp-sampling
   /auto_examples/07-tours/03-bias-field
   /auto_examples/07-tours/04-gradient-nonlinearity
   /auto_examples/07-tours/05-spiral-deblurring
   /auto_examples/07-tours/06-navigator-motion
   /auto_examples/07-tours/07-epi-susceptibility-distortion
   /auto_examples/07-tours/08-noise-prewhitening
   /auto_examples/07-tours/09-grappa-and-spirit
   /auto_examples/07-tours/10-partial-fourier
   /auto_examples/07-tours/11-phase-unwrapping
   /auto_examples/07-tours/12-radial-on-the-grid
   /auto_examples/07-tours/13-wave-encoding
   /auto_examples/07-tours/14-multi-shot-phase

