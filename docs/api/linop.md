# Linear operators

`bartorch.linop` represents a linear operator $A$ from a domain of C-order
shape `ishape` to a codomain of shape `oshape`, with its adjoint $A^H$ and its
normal operator $A^H A$.  Operators combine by `A @ B` (composition), `A + B`,
`A - B`, `c * A`, `A ** n`, `A.H` (adjoint), `A.T` (transpose) and `A[key]`
(restriction of the codomain); each result is a {obj}`~bartorch.linop.LinearOperator`,
and a composition of BART-backed operators is built as one BART operator.
{doc}`../explanations/encoding` describes the MRI encoding these operators
implement and {doc}`../explanations/learned-reconstruction` their autograd behaviour.

```{eval-rst}
.. py:module:: bartorch.linop
.. currentmodule:: bartorch.linop
```

| Operation | Result |
| --- | --- |
| `A(x)`, `A.forward(x)` | $Ax$; `A(x)` is recorded by autograd, `forward` is not |
| `A.adjoint(y)`, `A.H(y)` | $A^H y$ |
| `A.normal(x)`, `A.gram()` | $A^H A x$, and $A^H A$ as an operator |
| `A.cogram()` | $A A^H$ as an operator |
| `A.plan` | The encoding form an MRI operator was lowered into, or `None` |

## MRI encoding operators

| Object | Transform | Model |
| --- | --- | --- |
| {obj}`~bartorch.linop.CartesianSense` | FFT | Cartesian SENSE, $A = PFS$, with optional subspace basis and sampled-encode table |
| {obj}`~bartorch.linop.NoncartesianSense` | NUFFT | Non-Cartesian SENSE, $A = W\,\mathrm{NUFFT}\,S$, with optional density weights and subspace basis |
| {obj}`~bartorch.linop.WaveSense` | Wave-encoded FFT | Wave-CAIPI and Wave-Shuffling encoding |
| {obj}`~bartorch.linop.FieldCorrected` | Any of the above | Off-resonance correction by time segmentation, $\sum_l \operatorname{diag}(b_l)\,E\,\operatorname{diag}(c_l)$ |

## Wave calibration

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.wave_psf` | The wave point-spread function `WaveSense` takes, from the wave's phase-encode trajectory |
| {obj}`~bartorch.linop.wave_calibrate` | Gradient amplitude and delay of the wave, fitted to a wave-free calibration region |

## Operator class

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.LinearOperator` | Base class: forward, adjoint and normal applications, operator algebra, and operators defined by Python callbacks |

## Elementary operators

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.Identity` | Identity on a shape |
| {obj}`~bartorch.linop.Zero` | Zero operator |
| {obj}`~bartorch.linop.Diagonal` | Pointwise multiplication by a broadcast tensor |
| {obj}`~bartorch.linop.ComponentDiagonal` | Separate real scalings of the real and imaginary parts (real-linear) |
| {obj}`~bartorch.linop.Conj` | Complex conjugation (real-linear) |
| {obj}`~bartorch.linop.Real` | Real part (real-linear) |
| {obj}`~bartorch.linop.FFT` | Unitary Fourier transform along axes, centred by default |
| {obj}`~bartorch.linop.NUFFT` | Non-uniform Fourier transform along a trajectory, with optional weights and basis |
| {obj}`~bartorch.linop.Sampling` | Multiplication by a sampling pattern; its own adjoint |
| {obj}`~bartorch.linop.MultiplySum` | Multiplication by a tensor followed by summation over axes absent from the codomain |

## Matrix, convolution, finite-difference and smoothing operators

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.Sampling` | Multiplication by a sampling pattern, broadcast over the axes where it is one |
| {obj}`~bartorch.linop.Matrix` | Multiplication by a matrix along one axis |
| {obj}`~bartorch.linop.Convolve` | Convolution with a fixed kernel |
| {obj}`~bartorch.linop.Gradient` | Forward finite differences with circular boundary, stacked on a new leading axis |
| {obj}`~bartorch.linop.Sobolev` | A smooth image from k-space coefficients under a Sobolev weighting, as NLINV and `moba` fit coils and field maps |
| {obj}`~bartorch.linop.Grappa` | Lattice GRAPPA: the samples a periodic Cartesian lattice skips filled from calibrated kernels |
| {obj}`~bartorch.linop.SliceGrappa` | Split-slice GRAPPA: the bands of collapsed multiband k-space separated by calibrated kernels |
| {obj}`~bartorch.linop.spirit_consistency` | SPIRiT inconsistency `G - I` of multichannel k-space, a quadratic penalty for CG, ADMM or plug-and-play data consistency |

## Stacking and block composition

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.concatenate` | Operators applied to one input, outputs concatenated along an axis |
| {obj}`~bartorch.linop.stack` | Operators applied to one input, outputs stacked on a new axis |
| {obj}`~bartorch.linop.hstack` | Input split between operators, outputs summed |
| {obj}`~bartorch.linop.block_diag` | Block-diagonal operator |
| {obj}`~bartorch.linop.block` | Block matrix of operators |

## Operator algebra

Operators that rearrange, select or reduce the elements of an array.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.linop.Reshape` | Same elements under another shape |
| {obj}`~bartorch.linop.Transpose` | Exchange of two axes |
| {obj}`~bartorch.linop.Permute` | Permutation of the axes |
| {obj}`~bartorch.linop.Flip` | Reversal along axes |
| {obj}`~bartorch.linop.Roll` | Cyclic shift along one axis |
| {obj}`~bartorch.linop.RigidTransform` | Turn about the grid's centre and shift, by Fourier shears: unitary and circular |
| {obj}`~bartorch.linop.Pad` | Zero padding |
| {obj}`~bartorch.linop.Resize` | Centred cropping or zero filling |
| {obj}`~bartorch.linop.Extract` | Extraction of a block |
| {obj}`~bartorch.linop.Hankel` | Sliding-window (Hankel) embedding along one axis |
| {obj}`~bartorch.linop.Sum` | Sum over axes |
| {obj}`~bartorch.linop.ScaledSum` | Sum over axes divided by the square root of the number of terms |
| {obj}`~bartorch.linop.Mean` | Mean over axes |
| {obj}`~bartorch.linop.Repeat` | Repetition along axes |

## User-defined operators

{meth}`LinearOperator.from_callbacks` builds an operator from Python functions
for the forward, the adjoint and, optionally, the normal; BART calls them
through callbacks, one call into Python per application.  A subclass that
defines `forward` and `adjoint` in Python is equivalent.

Complete reconstructions with these operators are in
{doc}`../auto_examples/03-regularization/02-operators-and-solvers` and
{doc}`../auto_examples/04-non-cartesian/02-radial-sense`.
