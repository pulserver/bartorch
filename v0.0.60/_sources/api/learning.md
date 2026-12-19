# Learning

`bartorch.learning` provides neural networks for complex multi-dimensional images, patchwise computation, unrolled solvers, self-supervised data partitioning and variability-based uncertainty estimates. A denoiser used in a reconstruction is wrapped in {obj}`~bartorch.priors.ImplicitPrior`. Its `sigma` may vary with iteration and `step=True` passes the iteration index to the network. {doc}`../explanations/learned-reconstruction` describes differentiation and memory requirements.

```{eval-rst}
.. py:module:: bartorch.learning
.. currentmodule:: bartorch.learning
```

## Networks

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.UNet` | Residual U-Net for 2D or 3D real-valued channels, with optional frame dimension and conditioning on iteration, noise level and class. |
| {obj}`~bartorch.learning.ComplexNet` | Real-valued network applied to complex images, with leading dimensions and real/imaginary components represented as channels; peak normalization or whitening. |
| {obj}`~bartorch.learning.Patchwise` | Patchwise network evaluation with optional grid shifts, empty-patch skipping and mixed precision |
| {obj}`~bartorch.learning.NeighborhoodAttention3d` | Local multi-head attention on 3D feature maps with relative-position bias; complexity linear in the number of voxels for fixed window size. |

| Precision on the device | `Patchwise(dtype="auto")` |
| --- | --- |
| CUDA GPU supporting bfloat16 (Ampere or later) | bfloat16 |
| CUDA GPU without bfloat16 support (e.g. Turing) | float16 |
| CPU | float32; no mixed precision |

## Low-level neural network operations

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.neighborhood_attention3d` | Neighborhood attention on query, key and value tensors, using CUDA kernels when available, otherwise PyTorch |
| {obj}`~bartorch.learning.group_norm_silu` | Fused group normalization, noise-level modulation and SiLU on CUDA (float32 statistics); PyTorch fallback and autograd implementation |

## Unrolled reconstruction

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.Unrolled` | A fixed number of applications of an iteration block from {mod}`bartorch.optim` or {mod}`bartorch.nlop`, with shared or per-iteration parameters |

| `Unrolled` setting | Graph recorded | Memory | Gradient |
| --- | --- | --- | --- |
| default | All iterations | Iterations × one step | End to end |
| `detach=True` | One iteration at a time | One step | Within each iteration (greedy training with {meth}`Unrolled.steps`) |
| `checkpoint=True` | The states between iterations | States + one step | End to end; each step is computed twice |

## Self-supervised training

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.split` | Partition acquired samples into a reconstruction subset and a held-out loss subset. |

## Uncertainty

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.moments` | Voxelwise mean and variance across repeated randomized reconstructions |
| {obj}`~bartorch.learning.calibrate` | Empirical quantile-based calibration factor relating reconstruction spread to reference error |

## Complex values as channels

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.as_real` | Real and imaginary parts on a new leading axis |
| {obj}`~bartorch.learning.as_complex` | Inverse of {obj}`~bartorch.learning.as_real` |

## Training stages

These classes require `lightning` and `torchio` (`pip install bartorch[learning]`); the dependencies are imported lazily when the classes are requested.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.Reconstruction` | A `LightningModule` training a denoiser, an unrolled network greedily, or an unrolled network end to end, supervised or self-supervised, with CPU-resident batches |
| {obj}`~bartorch.learning.RandomGain` | A `torchio` transform applying the same random complex gain to every image of a subject |

Lessons 10 and 11 of the {doc}`Course <../examples/course>` and the learning
workflows of the {doc}`Tours <../examples/tours>` train networks built from
these objects.
