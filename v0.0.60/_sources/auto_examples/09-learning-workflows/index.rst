

.. _sphx_glr_auto_examples_09-learning-workflows:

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

   /auto_examples/09-learning-workflows/01-networks-for-complex-volumes
   /auto_examples/09-learning-workflows/02-staged-training
   /auto_examples/09-learning-workflows/03-self-supervised-training
   /auto_examples/09-learning-workflows/04-annealed-plug-and-play
   /auto_examples/09-learning-workflows/05-uncertainty

