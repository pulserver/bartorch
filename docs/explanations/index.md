# Explanations

These pages build one reconstruction from the bottom up, in the order of the
table. The running example is one axial slice of a numerical phantom, from 8
receive coils on a $256\times 256$ matrix, sampled at every fourth
phase-encoding line plus 24 calibration lines, with noise. Zero-filling folds
it four times over; each page adds the piece the previous one lacks.

The first pages set up the objects of a reconstruction: the data layout, the
encoding operator that predicts the samples from an image, its non-Cartesian
form, the penalties that encode what is known about the image, and the algebra
that combines operators. The next pages minimize the resulting objective:
which solver for which form, and how to set its step size and the weight of
each penalty. Execution and performance state how each call runs. The last two
pages lift the remaining assumptions: coil maps and relaxation times become
unknowns of a nonlinear model, and a trained network replaces the hand-written
penalty.

| Page | Explains |
| --- | --- |
| {doc}`data-layout` | Conventions: tensor axes, trajectory units, Fourier scaling, image geometry |
| {doc}`encoding` | The forward model of a scan: the running slice, zero-filling and SENSE encoding |
| {doc}`non-cartesian` | Samples off the grid: the NUFFT, density compensation and the Toeplitz normal |
| {doc}`regularizers` | The objective: data consistency, penalties and their proximal operators |
| {doc}`operator-algebra` | Combining operators: composition, sums, stacking and adjoints |
| {doc}`solvers` | Least squares by CG, and which algorithm for which form of objective |
| {doc}`step-size` | Step size from the largest eigenvalue, and data scaling for the weight |
| {doc}`execution-model` | How each call reaches BART on the CPU or a CUDA device |
| {doc}`performance` | Precision and the libraries behind BLAS, LAPACK, the FFT and the NUFFT |
| {doc}`nonlinear` | Coil maps and relaxation times as unknowns: the Gauss-Newton step |
| {doc}`learned-reconstruction` | Networks in place of the proximal step, and gradients through a reconstruction |

```{toctree}
:hidden:

data-layout
encoding
non-cartesian
regularizers
operator-algebra
solvers
step-size
execution-model
performance
nonlinear
learned-reconstruction
```
