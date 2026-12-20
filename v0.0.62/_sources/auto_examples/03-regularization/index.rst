

.. _sphx_glr_auto_examples_03-regularization:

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


.. toctree::
   :hidden:

   /auto_examples/03-regularization/01-operators-and-solvers
   /auto_examples/03-regularization/02-regularized-reconstruction

