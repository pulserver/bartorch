# Execution model

```{admonition} TL;DR
:class: tldr

- Tensors cross into BART by pointer; the parallelism is inside each call.
- Operators and solvers run on the device of their tensors.
```

Every step of a reconstruction calls BART. Where a call runs, and how its tensors cross into BART, decides whether it can sit inside a training loop or on a GPU.

BART is called as any PyTorch function is: tensors in, on the CPU or on a
CUDA device, and tensors out. The level follows the task. A standard
reconstruction is one call to an app. An encoding BART has
no command for, a solver inside an outer loop, or a gradient through the
reconstruction needs the operators and solvers. Calibration, trajectories and
simulation are tools.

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

A tensor crosses as its data pointer and its shape reversed into a BART
dimension vector ({doc}`data-layout`). Arrays BART allocates come from
PyTorch, on the device of the call. One Python thread calls into BART at a
time; the parallelism is inside the call, on OpenMP threads.

## GPU execution

Operators and solvers work on device memory directly, with cuFFT, cuBLAS and
cuFINUFFT. A few commands allocate host temporaries and mix them with their
inputs; those are given host copies, and their results come back on the card.

(openmp-runtime)=

## OpenMP runtime

BART and FINUFFT link the OpenMP runtime PyTorch ships, and the wheels carry
none of their own, because LLVM's runtime ends the process when a second copy
starts. On Linux this needs PyTorch 2.7.1 or later.

The same call can still differ in speed and in its last digits between machines.

:::{note}
- {doc}`../api/functions`: threads, input copies and the CUDA settings.
:::

:::{tip}
- {doc}`../auto_examples/01-basics/01-tensors-and-commands`: BART commands on tensors.
- {doc}`../auto_examples/03-regularization/02-operators-and-solvers`: `pics` assembled from an operator and a solver.
:::
