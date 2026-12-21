

.. _sphx_glr_auto_examples_06-learning:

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


.. toctree::
   :hidden:

   /auto_examples/06-learning/01-plug-and-play
   /auto_examples/06-learning/02-modl-with-admm

