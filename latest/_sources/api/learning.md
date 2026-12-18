# Learning

`bartorch.learning` provides neural networks for complex multi-dimensional images, patchwise computation, unrolled solvers, self-supervised data partitioning and variability-based uncertainty estimates. A denoiser used in a reconstruction is wrapped in {obj}`~bartorch.priors.ImplicitPrior`. Its `sigma` may vary with iteration and `step=True` passes the iteration index to the network. {doc}`../explanations/learned-reconstruction` describes differentiation and memory requirements.

```{eval-rst}
.. py:module:: bartorch.learning
.. currentmodule:: bartorch.learning
```

## Networks

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.UNet` | Residual UNet on 2D or 3D real channels, optionally over a frame axis, conditioned on the iteration index, the noise level and a class |
| {obj}`~bartorch.learning.ComplexNet` | A real network applied to complex images, their leading axes and real and imaginary parts as its channels, normalized by the peak or whitened |
| {obj}`~bartorch.learning.Patchwise` | Patchwise network evaluation with optional grid shifts, empty-patch skipping and mixed precision |
| {obj}`~bartorch.learning.NeighborhoodAttention3d` | Multi-head attention of each voxel of a 3D feature map over a window around it, with a bias per relative position; linear in the volume |

| Precision on the device | `Patchwise(dtype="auto")` |
| --- | --- |
| Card with bfloat16 (Ampere and later: A40, RTX 4000 Ada) | bfloat16 |
| Card without it (Turing: T4) | float16 |
| Host | single precision, no mixed precision |

## Low-level neural network operations

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.neighborhood_attention3d` | Neighborhood attention on query, key and value tensors, using CUDA kernels when available, otherwise PyTorch |
| {obj}`~bartorch.learning.group_norm_silu` | Fused group normalization, noise-level modulation and SiLU on CUDA (float32 statistics); PyTorch fallback and autograd implementation |

## Iterations as networks

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.Unrolled` | A fixed number of applications of an iteration block from {mod}`bartorch.optim` or {mod}`bartorch.nlop`, with shared or per-iteration parameters |

| `Unrolled` setting | Graph recorded | Memory | Gradient |
| --- | --- | --- | --- |
| default | The whole stack | Iterations × one step | End to end |
| `detach=True` | One iteration at a time | One step | Of each step alone (greedy training with {meth}`Unrolled.steps`) |
| `checkpoint=True` | The states between iterations | States + one step | End to end; each step is computed twice |

## Training without a reference

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.split` | Partition of the acquired samples into a set reconstructed from and a set held out, for self-supervised training |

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
| {obj}`~bartorch.learning.Reconstruction` | A `LightningModule` training a denoiser, an unrolled network greedily, or an unrolled network end to end, supervised or self-supervised, keeping the batch on the CPU |
| {obj}`~bartorch.learning.RandomGain` | A `torchio` transform multiplying every image of a subject by one random complex gain |

Lessons 10 and 11 of the {doc}`Course <../examples/course>` and the learning
workflows of the {doc}`Tours <../examples/tours>` train networks built from
these objects.
