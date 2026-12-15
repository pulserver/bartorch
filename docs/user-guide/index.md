# User guide

## Installation

```bash
python -m pip install bartorch
```

Python 3.10 or later.

| Requirement | Version |
| --- | --- |
| Python | 3.10 or later |
| PyTorch | CPU or CUDA build: 2.7.1 or later on Linux, 2.3 or later on macOS, 2.2 or later on Windows ({ref}`openmp-runtime`) |
| NumPy, SciPy | 2.2 and 1.13 or later |
| BlochSim, MRI-NUFFT | 0.0.10 and 1.0 or later |
| SimpleITK | 2.3 or later |
| ismrmrd, pydicom, nibabel | 1.14, 3.0 and 5.0 or later |

pip installs the requirements with bartorch. To choose the PyTorch build,
install PyTorch first with the command from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).

Extras are comma-separated:

```bash
python -m pip install 'bartorch[mkl,io]'
```

| Extra | Installs | Used by |
| --- | --- | --- |
| `cu11`, `cu12`, `cu13` | `bartorch-cuda11`, `bartorch-cuda12`, `bartorch-cuda13` (Linux x86-64) | CUDA devices ({ref}`gpu-builds`) |
| `mkl` | Intel MKL (Linux x86-64) | BLAS, LAPACK and FFT routines, and FINUFFT's FFT |
| `learning` | Lightning, TorchIO | {class}`~bartorch.learning.Reconstruction`, {class}`~bartorch.learning.RandomGain` |
| `pyhysco` | PyHySCO (GPL-3.0-only) | {func}`bartorch.tools.correct_susceptibility` |

DeepInverse (`pip install deepinv`) is used by {func}`bartorch.interop.to_deepinv`
and Triton by {func}`~bartorch.tools.deblur` on a CUDA device; neither has an
extra.

Verify the installation:

```python
import bartorch
import bartorch.tools as bt

print(bartorch.__version__, bartorch.bart_version())
bartorch.show_config()
print(bt.phantom(32).shape)
```

(gpu-builds)=
### GPU builds

A CUDA device needs a CUDA build of PyTorch and the bartorch library compiled
for the same CUDA major version, installed by an extra. Linux x86-64 only.

| PyTorch build (`torch.version.cuda`) | Command |
| --- | --- |
| 11.8 | `python -m pip install 'bartorch[cu11]'` |
| 12.x | `python -m pip install 'bartorch[cu12]'` |
| 13.x | `python -m pip install 'bartorch[cu13]'` |

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'bartorch[cu12]'
```

The CUDA 11.8 build runs on drivers from 450.80 by minor-version compatibility,
with PyTorch's `cu118` build (PyTorch 2.7 is the last release that has one).
The CUDA build contains BART's kernels and cuFINUFFT for compute capabilities
7.5, 8.0 and 9.0, with the 8.0 code serving 8.6 and 8.9 and PTX for newer
devices. If the CUDA major version of PyTorch and the installed bartorch
release do not match, import raises an `ImportError` naming the extra to
install. {func}`bartorch.cuda_available` and `cuda=ON` in
{func}`bartorch.show_config` report the library loaded.

## Platforms

| Platform | Wheels | GPU kernels |
| --- | --- | --- |
| Linux x86-64, glibc 2.28 or later | Yes | CUDA 11, 12, 13 |
| Windows 10 or later, x86-64 | Yes | None |
| macOS, Linux aarch64 | Source distribution | None |

The source distribution compiles on installation ({ref}`source-builds`).

## Limits

- Apple MPS devices are not supported.
- CUDA builds exist for Linux x86-64 only.
- A call whose tensors sit on different devices raises `ValueError`.
- BART's `niht` solver cannot run: `WaveletNIHT` and `ImageNIHT` terms raise
  `NotImplementedError` at solve time.

## Getting help

| Topic | Where |
| --- | --- |
| Bugs, documentation defects, feature requests, questions | [Issue tracker](https://github.com/pulserver/bartorch/issues/new/choose) |
| GitHub Discussions | Not enabled |
| Vulnerabilities | [Private vulnerability reporting](https://github.com/pulserver/bartorch/security) |

A bug report contains the traceback, a minimal script on synthetic data
({func}`bartorch.tools.phantom`), `bartorch.__version__`, the output of
{func}`bartorch.show_config`, and the Python, PyTorch and operating-system
versions.

```{toctree}
:hidden:

command-line
```
