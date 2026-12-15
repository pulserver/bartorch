# Explanations

| Page | Explains |
| --- | --- |
| {doc}`execution-model` | How a BART command runs on tensors: tools, apps, operators, devices and threads |
| {doc}`data-layout` | Tensor axes as BART dimensions, trajectory units and Fourier conventions |
| {doc}`encoding` | The MRI forward operator, its algebra and its normal operator |
| {doc}`non-cartesian` | The NUFFT, density compensation and the Toeplitz normal operator |
| {doc}`regularizers` | Penalties, their proximal operators and implicit priors |
| {doc}`solvers` | The choice of iteration, step size and regularization weight |
| {doc}`nonlinear` | Nonlinear signal models, the Gauss-Newton step and parameter maps |
| {doc}`learned-reconstruction` | Gradients through a reconstruction and networks inside it |
| {doc}`performance` | Precision, threads and the libraries behind BLAS, LAPACK and the FFT |

```{toctree}
:hidden:

execution-model
data-layout
encoding
non-cartesian
regularizers
solvers
nonlinear
learned-reconstruction
performance
```
