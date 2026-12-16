<!-- badges -->

<!-- /badges -->

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/bartorch-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/bartorch-logo.svg" alt="bartorch" width="440">
</picture></p>

**bartorch is a Python library for running** [**BART**](https://mrirecon.github.io/bart/) **reconstructions on** [**PyTorch**](https://pytorch.org/) **tensors, on the CPU and on CUDA devices.**

BART runs inside the Python process, and its operators are differentiable.

- **Documentation:** <https://pulserver.github.io/bartorch/stable/>
- **Source code:** <img src="https://raw.githubusercontent.com/primer/octicons/main/icons/mark-github-16.svg" alt="GitHub" height="16"> [pulserver/bartorch](https://github.com/pulserver/bartorch)
- **Bug reports:** <img src="https://raw.githubusercontent.com/primer/octicons/main/icons/mark-github-16.svg" alt="GitHub" height="16"> [pulserver/bartorch#issues](https://github.com/pulserver/bartorch/issues)
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/bartorch/stable/auto_examples/01-basics/01-tensors-and-commands.html)

## Main features

- **Every BART command as a function.** Tools take and return PyTorch tensors, on
  the CPU or on a CUDA device, with options named in words.
- **BART's reconstructions.** `pics`, `moba`, `mobafit` and `pocsense` as
  functions of k-space, bit-identical to the command on a Cartesian grid.
- **Composable encoding operators.** SENSE, NUFFT, wave and field-corrected
  encodings combine with `@` and `+` and are solved by BART's iterations.
- **Differentiable.** An operator applied to a tensor that requires a gradient
  is recorded by autograd, so a network trains through a reconstruction.
- **Fast non-uniform FFT.** [FINUFFT](https://finufft.readthedocs.io/) on the host and cuFINUFFT on a card.
- **In process.** No `.cfl` files, no `bart` executable, no subprocess.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/architecture.svg" alt="bartorch architecture: tools, apps, and operators with solvers over one embedded BART" width="760">
</picture></p>

## How it works

1. A PyTorch tensor goes into a BART tool, app or operator, on the host or on a card.
2. BART runs in the same process; an error in BART raises `bartorch.BartError`.
3. FINUFFT, cuFINUFFT and the system's BLAS, LAPACK and FFT libraries serve the transforms.
4. The result is a tensor, and autograd records it through operators and solvers.

## Installation

```bash
pip install bartorch
pip install "bartorch[cu12]"  # CUDA 12; cu13 for CUDA 13, cu11 for CUDA 11.8
```

Python 3.10 or later and PyTorch 2.2 or later; wheels for Linux x86-64 and
Windows x86-64, a source distribution elsewhere.

## Usage

```python
import bartorch.tools as bt
from bartorch import apps, priors

kspace = bt.phantom(128, coils=8, kspace=True)  # (coils, z, y, x)
maps = bt.ecalib(bt.cc(kspace, channels=4), maps=1)

image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
```

## Documentation

- [User guide](https://pulserver.github.io/bartorch/stable/user-guide/index.html): installation, platforms, limits, command line.
- [Examples](https://pulserver.github.io/bartorch/stable/examples/index.html): course and tours, each opening in Colab.
- [Explanations](https://pulserver.github.io/bartorch/stable/explanations/index.html): data layout, encoding operators, solvers and the other concepts.
- [API reference](https://pulserver.github.io/bartorch/stable/api/index.html): every public function and operator.
- [Developer guide](https://pulserver.github.io/bartorch/stable/developer-guide/index.html): install, testing, pull requests, releases.

## Citation

bartorch has no publication of its own. Please cite BART
([Uecker et al., doi:10.5281/zenodo.592960](https://doi.org/10.5281/zenodo.592960))
and the papers behind the methods used (ESPIRiT, compressed sensing,
nonlinear inversion, ...), and report the bartorch version.
[Contributors and citation](https://pulserver.github.io/bartorch/stable/misc/contributors.html)
lists the references.

## Contributing

See the [developer guide](https://pulserver.github.io/bartorch/stable/developer-guide/index.html).

## License

MIT. The embedded BART (BSD-3-Clause), FINUFFT (Apache-2.0) and the other
bundled code keep their own licenses; see
[License and third-party notices](https://pulserver.github.io/bartorch/stable/misc/license.html).
bartorch is an independent project, not affiliated with or endorsed by the BART
developers, the PyTorch Foundation or The Linux Foundation. The logo combines
BART's mark with the PyTorch logo's flame; PyTorch, the PyTorch logo and any
related marks are trademarks of The Linux Foundation.
