# Execution model

```{admonition} TL;DR
:class: tldr

- Compatible tensors are passed by pointer; computations within a call are parallelized.
- Operators and solvers run on the device of their tensors.
```

bartorch embeds BART in the Python process rather than invoking its command-line executable. Data enter and leave through PyTorch tensors; there is no intermediate CFL file for a Python call. The interface depends on the task: tools expose BART commands, apps implement reconstruction pipelines, and operators and solvers allow custom encodings and differentiable computation.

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

## Tensor transfer

A compatible tensor is passed as a data pointer and a BART dimension vector in reversed order ({doc}`data-layout`). Conversion is required for incompatible dtype or memory layout. BART obtains output buffers through PyTorch's allocator on the device used by the call. Calls into the embedded BART library are serialized; CPU parallelism within a call uses OpenMP.

## GPU execution

Operators and solvers work on device memory directly, with cuFFT, cuBLAS and
cuFINUFFT. Commands requiring CPU-only temporary buffers transfer input tensors to the CPU, execute there and copy results back to the originating CUDA device.

(openmp-runtime)=

## OpenMP runtime

BART and FINUFFT link the OpenMP runtime PyTorch ships, and the wheels carry
none of their own, to prevent duplicate OpenMP runtimes from terminating the process. Linux requires PyTorch 2.7.1 or later.

:::{note}
- {doc}`../api/functions`: threads, input copies and the CUDA settings.
:::

:::{tip}
- {doc}`../auto_examples/01-basics/01-tensors-and-commands`: BART commands on tensors.
- {doc}`../auto_examples/03-regularization/01-operators-and-solvers`: `pics` assembled from an operator and a solver.
:::
