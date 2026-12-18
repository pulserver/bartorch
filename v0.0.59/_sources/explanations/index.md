# Explanations

MRI reconstruction is an inverse problem: estimate the image or tissue parameters that explain the acquired k-space data. Most reconstructions combine a physical encoding model with regularization informed by prior knowledge. bartorch exposes BART's encoding operators, regularizers and numerical solvers on PyTorch tensors, allowing conventional, model-based and learned reconstruction within the same framework.

| Page | Contents |
| --- | --- |
| {doc}`data-layout` | Tensor dimensions, trajectory units and Fourier conventions |
| {doc}`encoding` | The MRI signal equation, SENSE and undersampling |
| {doc}`non-cartesian` | NUFFT, density compensation and Toeplitz normal operators |
| {doc}`regularizers` | Regularization functionals and proximal operators |
| {doc}`operator-algebra` | Composition, adjoints and structured encoding operators |
| {doc}`solvers` | Least squares and proximal optimization methods |
| {doc}`step-size` | Gradient step sizes and normalization of the data term |
| {doc}`execution-model` | CPU and CUDA execution, memory and runtime |
| {doc}`performance` | Numerical precision, backends and accuracy |
| {doc}`nonlinear` | Joint coil estimation and quantitative parameter mapping |
| {doc}`learned-reconstruction` | Learned priors, differentiable solvers and uncertainty |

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
