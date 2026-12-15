# Learning

`bartorch.learning` holds neural networks for complex, high-dimensional images
and what places them in this package's iterations: a network for images
carrying frames or subspace coefficients, patchwise execution on a device of an
image held on the host, unrolled iterations, the partition of the acquired
samples for training without a reference, and a voxel-wise uncertainty.  A
network used as a regularizer is a {obj}`~bartorch.priors.ImplicitPrior`,
whose `sigma` may be a schedule over the iterations and which with `step=True`
hands the network the iteration index.  {doc}`../explanations/learned-reconstruction`
describes how gradients pass through an unrolled iteration and the memory each
backward strategy uses.

```{eval-rst}
.. py:module:: bartorch.learning
.. currentmodule:: bartorch.learning
```

## Networks

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.UNet` | Residual UNet on 2D or 3D real channels, optionally over a frame axis, conditioned on the iteration index, the noise level and a class |
| {obj}`~bartorch.learning.ComplexNet` | A real network applied to complex images, their leading axes and real and imaginary parts as its channels, normalized by the peak or whitened |
| {obj}`~bartorch.learning.Patchwise` | A network applied patch by patch on a device, with a randomly shifted or rolled grid, empty patches skipped and mixed precision, to an image held elsewhere |
| {obj}`~bartorch.learning.NeighborhoodAttention3d` | Multi-head attention of each voxel of a 3D feature map over a window around it, with a bias per relative position; linear in the volume |
| {obj}`~bartorch.learning.neighborhood_attention3d` | The operation itself on queries, keys and values: through this library's CUDA kernels on a card, in plain torch elsewhere |
| {obj}`~bartorch.learning.group_norm_silu` | A diffusion UNet's group norm, noise-level scale and shift and SiLU in one pass over memory on a card (float32 statistics), plain torch elsewhere or under autograd |

| Precision on the device | `Patchwise(dtype="auto")` |
| --- | --- |
| Card with bfloat16 (Ampere and later: A40, RTX 4000 Ada) | bfloat16 |
| Card without it (Turing: T4) | float16 |
| Host | single precision, no mixed precision |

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
| {obj}`~bartorch.learning.moments` | Voxel-wise mean and variance of a randomized reconstruction repeated |
| {obj}`~bartorch.learning.calibrate` | The factor turning a spread into an interval with a stated coverage, by split conformal calibration |

## Complex values as channels

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.as_real` | Real and imaginary parts on a new leading axis |
| {obj}`~bartorch.learning.as_complex` | Inverse of {obj}`~bartorch.learning.as_real` |

## Training stages

These two need `lightning` and `torchio`, which
`pip install bartorch[learning]` installs; they are imported the first time
either name is asked for, so `import bartorch.learning` imports neither.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.learning.Reconstruction` | A `LightningModule` training a denoiser, an unrolled network greedily, or an unrolled network end to end, supervised or self-supervised, with the batch left on the host |
| {obj}`~bartorch.learning.RandomGain` | A `torchio` transform multiplying every image of a subject by one random complex gain |

Lessons 10 and 11 of the {doc}`Course <../examples/course>` and the learning
workflows of the {doc}`Tours <../examples/tours>` train networks built from
these objects.
