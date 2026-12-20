

.. _sphx_glr_auto_examples_08-workflows:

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


.. toctree::
   :hidden:

   /auto_examples/08-workflows/01-dynamic-golden-angle
   /auto_examples/08-workflows/02-subspace-t1-mapping
   /auto_examples/08-workflows/03-maps-from-scanner-images

