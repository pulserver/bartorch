

.. _sphx_glr_auto_examples_01-basics:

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


.. toctree::
   :hidden:

   /auto_examples/01-basics/01-tensors-and-commands
   /auto_examples/01-basics/02-from-kspace-to-image

