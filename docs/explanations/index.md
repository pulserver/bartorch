# Explanations

| Page | Explains |
| --- | --- |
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
| {doc}`data-layout` | Conventions: tensor axes, trajectory units, Fourier scaling, image geometry |

```{toctree}
:hidden:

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
data-layout
```
