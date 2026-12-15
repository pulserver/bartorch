# Performance

These settings matter when a reconstruction is timed, compared with BART's
`bart` executable, or run on a machine shared with other work. The library underneath
is BART's, but the linear algebra, the FFT and the non-uniform transform are
served by optimized libraries that bartorch finds at import, and the accuracy
of the NUFFT is a setting. {doc}`execution-model` states which tools run on a
CUDA device and how they are ordered against PyTorch's stream.

```{image} ../_static/architecture.svg
:class: only-light
:alt: PyTorch tensors enter the tools, apps and operators, which call the bartorch C ABI through ctypes; the ABI runs the embedded BART, whose non-uniform transforms and linear algebra come from substituted backends
:width: 100%
```

```{image} ../_static/architecture-dark.svg
:class: only-dark
:alt: PyTorch tensors enter the tools, apps and operators, which call the bartorch C ABI through ctypes; the ABI runs the embedded BART, whose non-uniform transforms and linear algebra come from substituted backends
:width: 100%
```

## Library order

At import, each routine is taken from the first source that exports it: MKL
when the `mkl` extra is installed, then PyTorch's `libtorch_cpu` (with
Accelerate on macOS), then SciPy's `cython_blas` and `cython_lapack`.
`BARTORCH_BLAS_LIBRARY` set to `mkl`, `torch`, `scipy` or a library path puts
that source first, and the others still fill what it lacks. On a GPU, BART calls
cuBLAS; eigendecompositions and SVDs run on the host table, since BART has no
GPU LAPACK. Timings of each source are in
{doc}`../developer-guide/internals/performance`.

## Precision

Every array BART reads or writes is `complex64`, so a `complex128` or real
input is converted, and the result is `complex64`. On the host, a NUFFT
tolerance below what single precision reaches at a given size is planned at the
tolerance it can reach.

## NUFFT accuracy

The default of $10^{-3}$ on a grid oversampled by 1.25 suits a reconstruction,
whose error is set by its data rather than by its transform. `oversampling` and
`width` of {class}`~bartorch.linop.NUFFT`, and `-o` and `-w` of the tools, ask
for another grid or kernel width; on a CUDA device only 2 and 1.25 are
accepted. {doc}`non-cartesian` describes the transform.

:::{note}
- {doc}`../api/functions`: threads, backend sources and the CUDA settings.
:::

:::{tip}
- {doc}`../auto_examples/04-non-cartesian/02-radial-sense`: a radial SENSE reconstruction, where the NUFFT dominates the time.
:::

