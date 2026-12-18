# Repository layout

The repository separates bartorch source code (`src/`), external dependencies (`external/`), tests and developer scripts.

| Path | Contents |
| --- | --- |
| `external/bart/` | BART, a Git submodule of the downstream fork `pulserver/bart` ({doc}`bart-fork`) |
| `external/finufft/` | FINUFFT and cuFINUFFT, a Git submodule of upstream `flatironinstitute/finufft` at one reviewed commit, built by its own CMake and linked into the library (`cmake/finufft.cmake`) |
| `external/pocketfft/`, `external/blocksruntime/` | Vendored FFT and Blocks runtime, with their licenses |
| `src/csrc/include/bartorch.h` | Public C ABI used by the Python ctypes interface |
| `src/csrc/compat/` | The `cblas.h`, `lapacke.h` and `fftw3.h` BART includes, and the OpenMP import definitions for Windows |
| `src/csrc/abi/` | Command execution, the in-memory CFL registry, CUDA stream ordering |
| `src/csrc/ops/` | Operators, the encoding executor, and BART-compatible iterative-solver configuration |
| `src/csrc/substitute/` | Components compiled in place of BART's: the FINUFFT NUFFT, point spread functions, the FFT and BLAS/LAPACK tables |
| `src/bartorch/` | The Python package; private modules begin with an underscore |
| `src/bartorch/_abi.py`, `_catalogue.py` | Generated from the header and from BART's command declarations |
| `src/cuda/` | The packages `bartorch-cuda11`, `bartorch-cuda12` and `bartorch-cuda13`: the same CMake project built with CUDA |
| `scripts/` | Scripts run by hand: tests, lint, documentation, generators, device checks, benchmarks, artwork and figures |
| `cmake/` | Build helpers: FINUFFT's configuration, and the OpenMP runtime the library binds to |
| `tests/` | The test suite |
| `docs/` | Documentation sources, the example gallery under `docs/gallery/`, and the Sphinx configuration |
| `docs/developer-guide/internals/design/` | Design records for maintainers, excluded from the built documentation |

The compiled library has no Python or PyTorch C API dependency. Python passes data pointers and reversed dimension vectors through ctypes, allowing the same platform-specific binary to serve supported Python and PyTorch versions.  Changes to BART's
behaviour are made by replacing a translation unit or by a compile definition,
never by editing the submodule checkout; `AGENTS.md` lists each replacement.
A change that belongs in BART itself goes to the fork, as {doc}`bart-fork`
describes.

## Python package

The public interfaces are flat: `bartorch` and each subpackage expose their public names through `__init__.py`. Internal modules use leading underscores. `tests/test_namespace.py` checks this convention.

| Path | Contents |
| --- | --- |
| `_fourier.py`, `_wavelet.py`, `_thresh.py`, `_util.py`, `_interp.py`, `_kspace.py`, `_settings.py` | The array functions and runtime settings re-exported as `bartorch.*` |
| `linop/`, `nlop/` | Linear and nonlinear operators; `linop/_form.py`: encoding representation and execution plan; `linop/_plan.py`: composition analysis |
| `optim/`, `priors/` | Iterative solvers, iteration blocks, regularizers and denoisers |
| `apps/` | BART's reconstructions assembled from operators and solvers |
| `learning/` | Networks for complex images, patchwise execution, self-supervised splitting, uncertainty, and the Lightning training stages in `_training.py` (`learning` extra) |
| `interop.py` | The DeepInverse adapter |
| `tools/` | BART commands, MRI data and image corrections (`_correct/`), and rigid-motion estimation and encoding (`_motion/`) |
| `cli/` | BART-compatible CLI: argument parsing in `_argv.py`, app routing in `_apps.py` |
| `io/` | CFL files, ISMRMRD raw data, DICOM and NIfTI images |
| `_abi.py`, `_lib.py`, `_marshal.py`, `_buffer.py` | The ctypes signatures, loading the library, ABI argument marshalling and tensor views over native buffers |
| `_dispatch.py`, `_operator.py`, `_grid.py` | Tensor command dispatch, common operator implementation and grid operations |
| `_flags.py`, `_layout.py` | Axis indices to BART dimensions and bitmasks, and the PyTorch layout of an MRI operator against BART's dimensions |
| `_backend.py`, `_finufft.py`, `_cuda.py` | BLAS/LAPACK and FFT backend selection, NUFFT configuration, CUDA runtime controls |
| `_catalogue.py`, `_options.py`, `_call.py`, `_coverage.py` | Command catalogue, option mapping, wrapper generation and public/private command coverage |
| `_reference.py` | Private BART reconstruction commands used as numerical references |

## Documentation sources

| Path | Contents |
| --- | --- |
| `docs/index.md` | Landing page: the README and the top-level toctree |
| `docs/user-guide/`, `docs/developer-guide/` | User and developer guides; `docs/developer-guide/internals/` holds the implementation detail behind the explanation pages |
| `docs/explanations/` | Conceptual explanations |
| `docs/examples/` | Examples index and Course/Tours navigation |
| `docs/gallery/` | Example scripts, one directory per section with its header `README.rst`, and `README.rst`, the header of sphinx-gallery's orphan root page |
| `docs/api/` | API category pages; their tables list the objects |
| `docs/api_objects.py` | Collects the objects from the API tables into `docs/api_objects.rst`, which generates one page per object under `docs/generated/` |
| `docs/_templates/autosummary/` | Templates of the generated object pages |
| `docs/misc/` | License, related projects, contributors and citation |
