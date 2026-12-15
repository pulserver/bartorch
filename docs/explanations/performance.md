# Performance

```{admonition} TL;DR
:class: tldr

- The linear algebra and the FFT come from MKL, PyTorch or SciPy, in that order.
- Every array BART handles is `complex64`.
```

The reconstruction of the slice gives the same image on every machine to within single precision, but not in the same time. Three settings decide speed and accuracy.

These settings matter when a reconstruction is timed, compared with BART's
`bart` executable, or run on a machine shared with other work. The library underneath
is BART's, but the linear algebra, the FFT and the non-uniform transform are
served by optimized libraries that bartorch finds at import, and the accuracy
of the NUFFT is a setting. {doc}`execution-model` states which tools run on a
CUDA device and how they are ordered against PyTorch's stream.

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

The NUFFT tolerance trades accuracy for speed. The remaining pages extend the linear model of the slice: to unknown coil maps and relaxation times, and to learned priors.

:::{note}
- {doc}`../api/functions`: threads, backend sources and the CUDA settings.
:::

:::{tip}
- {doc}`../auto_examples/04-non-cartesian/02-radial-sense`: a radial SENSE reconstruction, where the NUFFT dominates the time.
:::
