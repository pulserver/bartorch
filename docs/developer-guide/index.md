# Developer guide

This guide describes development and contribution procedures. Internal algorithms
and data representations are specified in the {doc}`../technical-reference/index`.

## Development install

```bash
git clone --recurse-submodules https://github.com/pulserver/bartorch.git
cd bartorch
CC=clang CXX=clang++ python -m pip install -e '.[dev]'
python -m pip install pre-commit 'codespell[toml]' -r docs/requirements.txt
pre-commit install
```

Install PyTorch first. The build requires clang or GCC 14 or later, and CMake 3.25 or later ({doc}`source-builds`). `./scripts/run_tests.sh` builds into `build/local` and runs the suite against `src/` without installing.

## Repo structure

**external**
: BART and FINUFFT as Git submodules, and the vendored FFT and Blocks runtime. Do not edit these dependency checkouts; BART changes belong in the downstream fork ({doc}`bart-fork`).

**src/csrc**
: The C library: the ABI in `include/bartorch.h`, command execution, operators and the components compiled in place of BART's. No Python or PyTorch API is used.

**src/cuda**
: The `bartorch-cuda11`, `bartorch-cuda12` and `bartorch-cuda13` packages, the same CMake project built with CUDA.

**src/bartorch**
: The Python package. Every public name is exported from `__init__.py`; modules beneath it are private and begin with an underscore.

**tests**
: pytest suite. File names follow the module they test.

**scripts**
: Developer commands for testing, lint, documentation, code generation, device checks, benchmarks and artwork.

**docs**
: Sphinx sources. `explanations/` holds concepts, `technical-reference/` the implementation detail behind them, `gallery/` the example scripts, `api/` the reference tables.

The module map of `src/bartorch` is in {doc}`layout`.

## Linting

We use ruff for formatting and linting and codespell for spelling.

```bash
./scripts/lint.sh
./scripts/lint.sh --fix
pre-commit run --all-files
```

Run the hooks over the repository before requesting a review. A hook that rewrites a file fails the commit; stage the file and commit again.

## Naming convention

- Python follows PEP 8; public functions carry type hints.
- Public arguments take axis indices into the C-order shape; BART's dimension numbers stay inside the native boundary.
- A wrapper around a BART command calls BART; PyTorch is used for reshaping around the call.
- C code in `src/csrc` is plain C at the ABI: no complex types, no variable-length arrays.
- Terms follow {doc}`terminology`.

## Docstrings

Docstrings are NumPy style with Parameters, Returns and Examples; every parameter with a default states it in its type line, as `maxiter : int, default=30`. `tests/test_docstrings.py` checks every public object. The rules are in {doc}`documentation`.

## Testing

```bash
./scripts/run_tests.sh
./scripts/run_tests.sh tests/test_solve.py -k pics
./scripts/run_tests.sh --cuda
```

Tests are pytest functions and fixtures whose names state the property tested. A numerical test compares BART with a reference outside BART: an independent FFT, an explicit sum, a closed form, a finite difference or an adjoint identity. CUDA cases skip without a device; `python scripts/check_device.py` checks the device path.

## Building the Documentation

```bash
./scripts/build_docs.sh
./scripts/build_docs.sh --online
```

Warnings are errors. The first command builds offline without executing the gallery; `--online` also resolves cross-references to Python, NumPy and PyTorch and checks them (nitpicky). Check how the changes render before requesting a review.

## Adding new Examples

Examples are `.py` files in `docs/gallery/<section>/` with `# %%` cells; the module docstring is the page title. An executed documentation build (`./scripts/build_docs.sh --execute`) runs every script, so data are generated or downloaded from a public host, never committed. List each new script in the appropriate Course or Tours table.

## Pull requests

1. Fork the repository, add it as a remote and create a topic branch.
2. Make one coherent change, with the tests and the documentation of the public behaviour it affects.
3. Run `./scripts/lint.sh`, `./scripts/run_tests.sh` and `./scripts/build_docs.sh`.
4. Commit, push to the fork and open a pull request against `pulserver/bartorch:main`, as a draft while work remains.
5. State in the description what changed, why, the commands run for validation, and the public API and documentation changes.

A change to the public API is described in an issue first. CI runs the suite on Linux and Windows, lint, spelling and the documentation build; a pull request is merged when CI passes and a maintainer has approved it.

## Release strategy

Versions are `vX.Y.Z` tags. A maintainer starts the tag workflow from the Actions page; the tag triggers the PyPI wheels and the versioned documentation. Generated files and submodule updates are listed in {doc}`maintenance`.

## Compatibility

- Python 3.10 or later.
- PyTorch 2.2 or later on Windows and 2.7.1 on Linux; the CI matrix specifies the tested versions. On macOS, the wheel build runs the test suite with the latest PyTorch.

```{toctree}
:hidden:

bart-fork
capabilities
documentation
layout
maintenance
source-builds
terminology
```
