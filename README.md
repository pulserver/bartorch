<!-- badges -->

<!-- /badges -->

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/bartorch-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/bartorch-logo.svg" alt="bartorch" width="440">
</picture></p>

**bartorch** embeds the [Berkeley Advanced Reconstruction Toolbox (BART)](https://mrirecon.github.io/bart/) in Python for MRI reconstruction on [PyTorch](https://pytorch.org/) tensors. It provides CPU and CUDA implementations of conventional and advanced reconstruction, with differentiable operators and solvers for learned reconstruction.

- **Documentation:** <https://pulserver.github.io/bartorch/stable/>
- **Source code:** <img src="https://raw.githubusercontent.com/primer/octicons/main/icons/mark-github-16.svg" alt="GitHub" height="16"> [pulserver/bartorch](https://github.com/pulserver/bartorch)
- **Bug reports:** <img src="https://raw.githubusercontent.com/primer/octicons/main/icons/mark-github-16.svg" alt="GitHub" height="16"> [pulserver/bartorch#issues](https://github.com/pulserver/bartorch/issues)
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/bartorch/stable/auto_examples/01-basics/01-tensors-and-commands.html)

## Main features

- **BART command wrappers and reconstruction pipelines.** Run commands on PyTorch tensors without intermediate files, and use reconstruction pipelines including `pics`, `moba`, `mobafit` and `pocsense`.
- **Composable MRI encoding.** Construct Cartesian and non-Cartesian SENSE, wave encoding, and off-resonance-corrected models using linear and nonlinear operators.
- **Differentiable reconstruction.** Integrate MRI operators and numerical solvers with PyTorch autograd.
- **Non-uniform FFT.** Use [FINUFFT](https://finufft.readthedocs.io/) on CPUs and cuFINUFFT on CUDA devices.
- **Native execution.** BART runs in the Python process without an external `bart` executable or subprocess.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/bartorch/main/docs/_static/architecture.svg" alt="bartorch architecture: tools, apps, and operators with solvers over one embedded BART" width="760">
</picture></p>

## Architecture

bartorch passes compatible tensor buffers to BART's C interface; BART uses FINUFFT, cuFINUFFT and compiled BLAS, LAPACK and FFT backends. Errors from BART are reported as Python exceptions (`bartorch.BartError`). Differentiable operators and solvers expose the backward computations to PyTorch autograd; direct BART command wrappers are not differentiable.

## Installation

```bash
pip install bartorch
pip install "bartorch[cu12]"  # CUDA 12; cu13 for CUDA 13, cu11 for CUDA 11.8
```

Python 3.10 or later. The minimum PyTorch version is 2.7.1 on Linux and 2.2 on Windows. Wheels are available for Linux and Windows x86-64; Linux aarch64 builds from the source distribution. macOS support and CI are temporarily suspended; source compatibility is retained but unvalidated. CUDA wheels are available for Linux x86-64.

## Usage

```python
import bartorch.tools as bt
from bartorch import apps, priors

kspace = bt.phantom(128, coils=8, kspace=True)  # (coils, z, y, x)
compressed = bt.cc(kspace, channels=4)
maps = bt.ecalib(compressed, maps=1)

image = apps.pics(compressed, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
```

The example simulates coil k-space, compresses eight channels into four virtual channels, estimates their coil sensitivities with ESPIRiT and reconstructs an image with wavelet regularization. The same compressed data must be used for calibration and reconstruction.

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
