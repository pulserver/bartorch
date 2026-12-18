# Performance

```{admonition} TL;DR
:class: tldr

- CPU BLAS/LAPACK routines are selected from MKL, PyTorch and SciPy; FFTs use their own backend selection.
- BART computations use `complex64`.
```

The accuracy and run time of reconstruction depend on the numerical libraries, precision and transform settings. CPU linear algebra and Fourier transforms use compiled libraries; CUDA execution uses the corresponding device implementations. Results can differ slightly across backends, especially for poorly conditioned inverse problems.

## Library order

At import, each routine is taken from the first source that exports it: MKL
when the `mkl` extra is installed, then PyTorch's `libtorch_cpu` (with
Accelerate on macOS), then SciPy's `cython_blas` and `cython_lapack`.
`BARTORCH_BLAS_LIBRARY` set to `mkl`, `torch`, `scipy` or a library path prioritizes the selected library; unresolved symbols are obtained from the remaining libraries. On a GPU, BART calls
cuBLAS; eigendecompositions and SVDs use the CPU LAPACK backend because BART does not provide GPU LAPACK. Timings of each source are in
{doc}`../developer-guide/internals/performance`.

## Precision

Every array BART reads or writes is `complex64`, so a `complex128` or real
input is converted, and the result is `complex64`. CPU NUFFT planning clamps the requested tolerance to the attainable accuracy for single precision at the given transform size.

## NUFFT accuracy

The default NUFFT settings use a tolerance of approximately $10^{-3}$ and an oversampling factor of 1.25. Assess transform accuracy relative to the data, problem conditioning and reconstruction requirements. `oversampling` and
`width` of {class}`~bartorch.linop.NUFFT`, and `-o` and `-w` of the tools, configure the oversampling factor or kernel width; on a CUDA device only 2 and 1.25 are
accepted. {doc}`non-cartesian` describes the transform.

:::{note}
- {doc}`../api/functions`: threads, backend sources and the CUDA settings.
:::

:::{tip}
- {doc}`../auto_examples/04-non-cartesian/02-radial-sense`: a radial SENSE reconstruction, where the NUFFT dominates the time.
:::
