# Source builds

(source-builds)=
## Source builds

pip builds the source distribution where no wheel exists, or when
`--no-binary bartorch` is passed.  The build needs:

| Tool | Requirement |
| --- | --- |
| C and C++ compiler | clang, or GCC 14 or later; older GCC is rejected at configuration, because BART's nested functions need clang's Blocks or GCC 14's heap trampolines.  On Windows, clang from MSYS2's CLANG64 environment with the packages `mingw-w64-clang-x86_64-{clang,cmake,ninja,llvm-openmp,llvm-tools}`, `clang64/bin` on `PATH` and `CMAKE_GENERATOR=Ninja` |
| CMake | 3.25 or later |
| Git and network access | FINUFFT fetches pinned xsimd, POET and DUCC0 dependencies, plus CCCL for CUDA builds. `CPM_SOURCE_CACHE` specifies a persistent dependency cache. |
| OpenMP | Linux: the compiler's runtime, for example `libomp-dev` with clang on Debian and Ubuntu; without it the library is built single-threaded (`openmp=FALSE` in {func}`bartorch.show_config`).  macOS: `omp.h` from Homebrew's `libomp`, or a directory named by `BARTORCH_OMP_INCLUDE_DIR`.  Windows: MSYS2's `llvm-openmp`.  On macOS and Windows only the header is used: the library links against PyTorch's runtime |
| CUDA toolkit (optional) | `nvcc`, 12.1 or later for compute capability 9.0 |

Select the compiler with `CC` and `CXX`, and pass CMake options using `-C cmake.define.NAME=VALUE`:

```bash
CC=clang CXX=clang++ python -m pip install bartorch --no-binary bartorch
python -m pip install bartorch --no-binary bartorch \
    -C cmake.define.BARTORCH_CUDA=ON \
    -C cmake.define.BARTORCH_CUDA_ARCHITECTURES="80;86"
```

| CMake option | Default | Effect |
| --- | --- | --- |
| `BARTORCH_OPENMP` | `ON` | `OFF` builds a single-threaded library |
| `BARTORCH_CUDA` | `OFF` | Compiles BART's CUDA kernels and cuFINUFFT into the library |
| `BARTORCH_CUDA_ARCHITECTURES` | `75;80;90` | Compute capabilities for BART's kernels and cuFINUFFT; PTX is added for the last |
| `BARTORCH_FINUFFT_SIMD` | `x86-64-v2;x86-64-v3;x86-64-v4` on x86-64 Linux and Windows | Additional x86-64 levels of FINUFFT's CPU transform; empty builds the baseline alone |
| `BARTORCH_FINUFFT_MKL_MODULES` | `AUTO` on x86-64 Linux | Each SIMD level also built on oneMKL's FFT, when oneMKL's headers (`mkl-include`) are present; `OFF` leaves them out |
| `BARTORCH_FINUFFT_FFT` | `AUTO` (DUCC0) | `MKL` links FINUFFT's FFT to oneMKL's FFTW3 interface; x86-64 Linux only, with `pip install mkl mkl-devel` |

## FINUFFT backends

The default FINUFFT CPU FFT backend is DUCC0. On x86-64 Linux and Windows, the build includes a baseline x86-64 implementation and separate SIMD modules for x86-64-v2 (SSE4.2), x86-64-v3 (AVX2 and FMA) and x86-64-v4 (AVX-512). Runtime dispatch selects the highest level supported by the processor.  The environment variable
`BARTORCH_FINUFFT_SIMD` selects another level, `x86-64` for the baseline;
`finufft_simd` in {func}`bartorch.show_config` lists the levels built.

On x86-64 Linux, each SIMD level can also be compiled against the oneMKL FFT interface. If the matching MKL module and runtime are available, it takes precedence over DUCC0. The `finufft_fft` entry in `bartorch.show_config()` identifies the selected backend.

## Toolchain

Building from a Git checkout requires the toolchain listed above and initialized BART and FINUFFT submodules. CUDA builds additionally require:

- a host compiler `nvcc` accepts, named by `CUDAHOSTCXX` when the compiler that
  builds BART is newer (CUDA 12.6 accepts GCC 13 at the newest; BART needs
  GCC 14 or clang);
- optionally MathDx, for the paired and octet Toeplitz kernels (cuFFTDx) the CUDA wheels
  carry: `pip install nvidia-mathdx==25.6.0` and
  `-DBARTORCH_MATHDX_DIR=<site-packages>/nvidia/mathdx`.

## Local builds

`./scripts/run_tests.sh` builds the native library incrementally in `build/local`, regenerates derived files and executes pytest against `src/` without installing the package. Additional arguments are forwarded to pytest.

```bash
./scripts/run_tests.sh
./scripts/run_tests.sh tests/test_solve.py -k pics
BARTORCH_BUILD_DIR=$PWD/build-clang CC=clang CXX=clang++ ./scripts/run_tests.sh --rebuild
./scripts/run_tests.sh --cuda
```

| Option | Effect |
| --- | --- |
| `--rebuild` | Configure the build directory again before building |
| `--cuda` | Configure with `-DBARTORCH_CUDA=ON`; implies `--rebuild` |
| `--no-build` | Run tests using the existing native library |
| `--no-generate` | Skip regenerating `_abi.py` and `_catalogue.py` |

The same steps by hand:

```bash
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build build/local -j
BARTORCH_LIBRARY=$PWD/build/local/libbartorch.so PYTHONPATH=src pytest tests/
```

The library is `libbartorch.dylib` on macOS and `libbartorch.dll` on Windows;
`run_tests.sh` handles Linux and macOS.  Keep builds with different compilers
or CUDA settings in separate build directories.  The CUDA tests skip without a
device; on a machine with one, `python scripts/check_device.py` validates CUDA components in dependency order.
