# bartorch, for an agent working on it

bartorch embeds BART, the Berkeley Advanced Reconstruction Toolbox, in a
Python process and drives it on torch tensors. The compiled part is a plain
C library with a small C ABI; Python reaches it through ctypes.

`SKILLS.md` indexes the skills under `.claude/skills/`: the procedures for
building and testing the package and for writing documentation. This page
states the rules; a skill states how a recurring task is carried out under
them.

## The shape of the repository

Four directories at the top, and a file belongs to whichever it is: `src/` is
everything written here, `external/` everything that is not, `tests/` and
`docs/` the rest.  Nothing of ours sits outside `src/`, and nothing of anyone
else's sits inside it.

| Path | What is in it |
| --- | --- |
| `external/bart/` | BART, as a git submodule of the downstream fork `pulserver/bart`. |
| `external/finufft/` | FINUFFT and cuFINUFFT, as a git submodule of upstream `flatironinstitute/finufft` at one reviewed commit, unmodified. |
| `external/pocketfft/`, `external/blocksruntime/` | Vendored with their licenses. |
| `src/bartorch/` | The Python package. |
| `src/csrc/` | The compiled library. |
| `scripts/` | Everything a developer runs by hand: the two generators, the docs build, the suite, the device check. |
| `cmake/` | What the build system runs and a person does not. |
| `tests/`, `docs/` | The rest. |

`src/csrc/` is three things, and a file belongs to whichever it is: `abi/` is
the boundary -- what the host calls, and what BART's environment asks of the
host in return; `ops/` is what the host builds and drives; `substitute/` is
what runs in BART's place, both its own computations and the libraries it
would otherwise have been linked against.

| Path | What is in it |
| --- | --- |
| `src/csrc/include/bartorch.h` | The C ABI. The only header a host sees. Plain C: no complex types, no variable-length arrays. |
| `src/csrc/compat/` | The `cblas.h`, `lapacke.h` and `fftw3.h` BART includes. |
| `src/csrc/abi/api.c` | Command execution under BART's error catcher, log capture, threads. |
| `src/csrc/abi/memcfl.c` | The in-memory array registry, replacing `external/bart/src/misc/memcfl.c`. Arrays BART creates come from the host's allocator callback. |
| `src/csrc/abi/cuda.c` | Device selection, stream ordering against the caller's stream, and BART's memory cache. Present in both builds; the CPU build reports that it has no CUDA. |
| `src/csrc/abi/host_reads.c` | The entry points BART reads element by element, answered over a host copy when a tool is on a card. |
| `src/csrc/ops/ops.c` | Operators: host callbacks as BART linops and nlops, BART's own operators as handles, least squares and Gauss-Newton; and `bartorch_fft`, BART's `fft` command on an array run out of place, with the centring in the passes either side of the transform. |
| `src/csrc/ops/sense.c` | The one encoding executor, parameterised by the form: the coil slab loop, the streaming of a bank held as kernels, the contraction over terms, and `bartorch_encoding_operator` behind them, with the CUDA kernels beside it that the streamed normal is made of. |
| `src/csrc/ops/grid.c`, `grid.cuh` | The transforms on a grid a slab carries: the pattern-and-basis kernel, a table of sampled phase encodes, the wave front, the normal through cuFFT's callbacks, and the forward and adjoint with the centring folded into the image and the pattern. |
| `src/csrc/ops/iter.c` | The solve `pics` runs -- `italgo_config`, `lsqr2` -- over an operator and terms the host assembled. |
| `src/csrc/substitute/fft.cpp` | The FFTW guru interface BART plans with, executed by MKL where the process has it. |
| `src/csrc/substitute/backend.[ch]`, `ref_blas.c`, `cblas_shim.c`, `lapacke_shim.c` | CBLAS and LAPACKE as BART calls them, forwarded to a table of Fortran-ABI routines with reference BLAS as the fallback. |
| `src/csrc/substitute/fftw_bind.c` | The FFTW3 functions a FINUFFT module on oneMKL calls, forwarded to the ones the host hands over. |
| `src/csrc/substitute/finufft.c`, `nufft_finufft.c` | FINUFFT's and cuFINUFFT's plans through their C API, and BART's NUFFT operator built out of a pair of their plans -- and the normal, which stores one of those in BART's operator through `noncart/nufft_priv.h` rather than letting it grid one. |
| `src/csrc/substitute/openmp.c` | `__kmpc_dispatch_deinit` for an OpenMP runtime that lacks it, on macOS and Windows. |
| `src/csrc/substitute/critical.c` | OpenMP's critical-section entry points, forwarded to the runtime with a record per thread of the sections held, so that a section BART's error jumped out of is left when the catch returns. |
| `src/csrc/substitute/psf.c` | The three `compute_psf*` entry points, so that the adjoint transform a point spread function is comes from the substitution. |
| `src/cuda/` | The library compiled with CUDA as packages of their own, `bartorch-cuda11`, `bartorch-cuda12` and `bartorch-cuda13`: a pyproject per CUDA major version over the same CMake project (`BARTORCH_CUDA_PACKAGE`), and the `__init__.py` that makes the installed `bartorch_cudaNN/` a package.  `_lib.py` loads the one for torch's CUDA major version in place of the package's own library. |
| `src/bartorch/` | The package.  Every public interface is flat: `bartorch` and each subpackage export their names from `__init__.py`, and every module beneath them is private, named with a leading underscore.  Public: the functions in `_fourier.py`, `_wavelet.py`, `_thresh.py`, `_util.py`, `_interp.py`, `_kspace.py` (apodization windows and readout-oversampling removal) and `_settings.py`, re-exported as `bartorch.*`; `linop/` and `nlop/` (a class per operator); `optim/` (a class per BART iteration); `priors/` (BART's regularization terms, and its denoisers); `learning/` (networks for complex images, patchwise execution, self-supervised splitting, uncertainty, and in `_training.py` the Lightning training stages, which `learning/__init__.py` imports the first time `Reconstruction` or `RandomGain` is asked for); `apps/` (BART's reconstruction pipelines, assembled from this package rather than run as commands); `cli/` (BART's command line, served by this package); `tools/` (BART's applications that have no pipeline or operator counterpart, in five sections, and two with no BART command behind them: `_correct/`, corrections of data and images outside the reconstruction, and `_motion/`, rigid motion from navigators); `io/` (CFL files, ISMRMRD raw data, DICOM and NIfTI images); `interop.py` (the deepinv adapter).  Private: `_abi.py` (the ctypes signatures, generated from the header), `_lib.py` (finding and loading the library), `_marshal.py` (what an ABI argument looks like), `_backend.py` (which library serves BLAS and LAPACK), `_buffer.py` (a tensor over one of BART's buffers, host or device), `_dispatch.py` (running a command on tensors), `_operator.py` (what every operator shares), `_grid.py` (what the operations on a grid share, including BART's motion layout), `_finufft.py` and `_cuda.py` (the substitution's and the card's controls), `_catalogue.py` and `_options.py` (what BART declares, and what each option is called here), `_call.py` (the mark on a hand-written wrapper, and wrappers built from the catalogue), `_coverage.py` (where each command is exposed, or why not), `_reference.py` (the reconstruction commands the apps are tested against); inside `linop/`, `_form.py` (the encoding form and the plan it reports) and `_plan.py` (matching a composition against that form). |
| `scripts/gen_abi.py` | Generates `_abi.py` from `src/csrc/include/bartorch.h`. Run after changing the header; `tests/test_abi.py` fails when the checked-in file is not what it writes. |
| `scripts/gen_catalogue.py` | Generates `_catalogue.py` from the BART sources: every command, its arguments, and every option with both spellings. Run after a submodule bump. |
| `scripts/run_tests.sh` | Builds whatever changed on the C side, then runs the suite against `src/`, without installing. |
| `scripts/sources.py` | What the library is built from, in one place, so the script and `tests/test_build.py` cannot disagree about it. |
| `scripts/lint.sh` | Ruff over `src/` and `tests/`, which is what the lint workflow runs; `--fix` writes. |
| `scripts/benchmark_encodings.py` | The encoding timings `docs/developer-guide/internals/design/composed-encodings.md` records, one case per process, each printing the plan it was lowered into beside its times. |
| `scripts/benchmark_newton.py` | The Gauss-Newton timings `docs/developer-guide/internals/design/nonlinear-fusion.md` records, with the encoding applied as its normal and as a pair. |
| `scripts/benchmark_patchwise.py` | Time and peak card memory of a U-Net over a host-resident volume, whole and patch by patch, with serial and overlapped copies. |
| `scripts/build_docs.sh` | Builds the reference the way the workflow does. |
| `scripts/build_docs_pdf.sh` | Builds the documentation as one PDF, `bartorch-docs.pdf`. |
| `scripts/publish_docs.py` | Places a built site into the `gh-pages` branch as one version -- `latest` for `main`, the tag for a release, copied to `stable` when it is the newest -- and rewrites the root redirect and the `versions.json` the version switcher reads. |
| `scripts/make_artwork.py` | Draws the logo, the mark and the explanation figures under `docs/_static/`. |
| `scripts/check_device.py` | Everything a card can answer that a host cannot, in dependency order. |
| `cmake/embed.cmake` | Writes a file's bytes into a C array, for the LTO-IR the CUDA build links. |
| `cmake/finufft.cmake` | Builds `external/finufft` into the library, and again for each x86-64 level as a module beside it (`finufft_module.map` is what one exports) and on x86-64 Linux once more on oneMKL (`mkl_prefix.py` finds its header), and writes the notices of what it compiles in. |
| `cmake/openmp.cmake` | The OpenMP runtime BART and FINUFFT are bound to: the toolchain's on Linux, torch's on macOS and Windows. |

Every BART command is wrapped by hand, derived from the catalogue into a `tools` section, or
private with a reason in `_coverage.py`; `tests/test_tools.py` holds the partition, so a command
a BART update adds has to be placed.  `tests/test_docs.py` holds every public name to a place in
`docs/api/`, and `tests/test_docstrings.py` holds each documented default to the signature.

## Design rules

**No BART edit here.** Whatever bartorch needs BART to do differently is done
by leaving a translation unit out of the build and compiling one with the same
signatures, or by a compile definition. The submodule is `pulserver/bart`, a
downstream fork of Codeberg's `mrirecon/bart` whose `downstream` branch
carries a small patch stack; a generic portability fix or an embedding hook
belongs there, as a patch of its own, and FINUFFT, cuFFTDx, PyTorch and the
C ABI stay here (`docs/developer-guide/internals/bart-fork.md`). Moving the submodule
to a newer BART should be a pointer bump plus regenerating the tool wrappers.

**No torch or Python in the compiled code.** The library exports only the
`bartorch_*` ABI. Torch owns every tensor; the library sees data pointers and
BART-order dimension vectors. That is what makes one wheel per platform serve
every interpreter and torch version, and it is why a device pointer and a
stream cross the same ABI as a host pointer.

**BLAS, LAPACK and FFT come from compiled libraries in the process, never
from Python.** At import, `_backend.py` fills the routine table from, in
order: MKL when the `mkl` extra is installed, the library torch links, and
SciPy's `cython_blas` and `cython_lapack`, whose capsules hold the addresses
of the compiled OpenBLAS routines. A test asserts that every routine resolved
to a library and that no LAPACK entry fell back to the built-in reference.

MKL is preferred because it is the only one that covers all thirty routines —
torch links MKL statically and exports the thirteen it calls itself — and
because it is faster where it counts. On a 256x256 eight-coil dataset:

| | ecalib | pics | svd 512 |
| --- | --- | --- | --- |
| MKL | 0.13 s | 0.08 s | 0.04 s |
| torch + SciPy | 0.29 s | 0.08 s | 0.04 s |

The gap is all in `ecalib`, whose per-voxel eigendecompositions are the
LAPACK-heavy part; `pics` is FFT-bound and does not care. On small arrays MKL
loses instead, because it brings its own OpenMP runtime beside BART's and two
thread pools cost more than MKL saves there. Neither build showed a duplicate
OpenMP runtime error; `MKL_THREADING_LAYER=GNU` is the escape hatch if one
appears.

There is no MKL wheel for macOS, so a Mac gets Accelerate through torch and
SciPy's OpenBLAS for the rest. `BARTORCH_BLAS_LIBRARY` puts one source first:
`mkl`, `torch`, `scipy`, or a path, which is also how to benchmark one against
another.

On a device none of this applies: BART calls cuBLAS directly, and it has no
GPU LAPACK, so eigendecompositions and SVDs come back to the host table.

The FFT is planned through the FFTW guru interface and executed by MKL's DFTI,
filled from the same table, which on Linux is torch's own MKL and needs nothing
installed. MKL's FFTW interface is not used: it refuses more than
one loop dimension and BART passes one per dimension it is not transforming, so
DFTI takes the transformed axes and the longest loop axis and `src/csrc/substitute/fft.cpp`
walks whatever is left. It is given one thread: MKL is fast enough serially to
beat a threaded pocketfft, and a thread team of its own is a second OpenMP
runtime spinning against BART's, which inside a tool costs several times more
than the transform gains. Where no source has DFTI, which is macOS, and for a
description DFTI declines, the transform compiled into the library serves
instead. On a device it is cuFFT, through BART's own `fft-cuda.c`.
DFTI is taken through MKL's LP64 interface, whose `MKL_LONG` is `long`: 32
bits on Windows.  A length or stride past that is a description DFTI is not
handed -- the loop axis is walked instead, and a transformed axis leaves the
plan to pocketfft -- so LP64 is enough and ILP64 is not needed; the loop is
over BART's own `ptrdiff_t` strides.  BLAS and LAPACK take `int` everywhere,
and BART range-checks each extent before a call (`checked_int`).

**CUDA is the same ABI.** `-DBARTORCH_CUDA=ON` compiles BART's thirteen `.cu`
files with nvcc and links cudart, cuFFT and cuBLAS dynamically, which are the
three BART uses, so the wheel carries device code and nothing else: about 2 MB
of fatbinary for three architectures on top of the host library.
A released CUDA build is a package per CUDA major version (`src/cuda/`),
compiled with the oldest toolkit of that major torch ships, because a library
linked against one major's runtime does not load against another's, and PyPI
holds one wheel per name and platform.
`CUDA_GET_CUDA_DEVICE_NUM` switches BART to asking the driver whether a
pointer is on a device, which is what lets a torch CUDA tensor be passed to an
operator without being registered anywhere. Ordering is two events per call
rather than a synchronise: `bartorch_cuda_wait_for_stream` holds BART's
streams until torch's queued work has run and `bartorch_cuda_signal_stream`
does the reverse.

A tensor on a card selects that card for the length of the call, which is what
`bartorch._cuda.ordered` does, and that is also what turns BART's own device
path on: `bart_use_gpu` is what `-g` sets on the command line, so passing `-g`
to a tool as well changes nothing.

**FINUFFT is compiled in, from upstream.** `external/finufft` is
`flatironinstitute/finufft` at one reviewed commit, unmodified, and
`cmake/finufft.cmake` builds it through its own CMake as static libraries
linked into `libbartorch`: FINUFFT in every build, cuFINUFFT beside it when
`BARTORCH_CUDA` is on.  `src/csrc/substitute/finufft.c` includes `finufft.h`
and `cufinufft.h` and calls their plan API with the real options structs, so
no FINUFFT package is installed, located or loaded, and `_finufft.available()`
and `cuda_available()` report what the library was built with.  The static
archives' symbols stay out of the dynamic table (hidden visibility, and
`--exclude-libs` on Linux), so a `finufft` package some other code loads
beside it cannot bind to them.

The pin is master rather than a release because 2.6, which consolidates CPU
and CUDA under one CMake with the options used here, is not released yet; it
is `b3584138`, whose upstream CMake CI completed green.  A bump is a change of
its own (`docs/developer-guide/internals/maintenance.md`).  A change FINUFFT needs goes
upstream rather than into the checkout.

The build fetches what FINUFFT's CMake pins -- xsimd, POET and DUCC0, and
CCCL where a CUDA toolkit lacks it -- through FINUFFT's CPM, so a source build
needs git and network access unless `CPM_SOURCE_CACHE` already holds them.
Their notices are written at configure time and installed into the wheel's
`.dist-info/licenses/finufft-dependencies/`.

FINUFFT's FFT is DUCC0's (`FINUFFT_USE_DUCC0`) in every wheel.  FFTW itself
is GPL and is not built.  On x86-64 Linux each SIMD module is built a
second time on FINUFFT's FFTW path against oneMKL's `fftw3.h` (`mkl-include`,
headers only), linking no MKL: `src/csrc/substitute/fftw_bind.c` forwards the
sixteen FFTW3 functions through pointers `_backend` hands over from the
`libmkl_rt` the `mkl` extra installs, and those modules are preferred once it
has.  `BARTORCH_FINUFFT_FFT=MKL` is the other alternative: a
source build on x86-64 Linux that links FINUFFT's own FFTW path against
oneMKL's FFTW3 interface in `libmkl_rt`, the library the `mkl` extra puts in
the process for BART's tables too.  It is not the default because that
interface is in the `mkl` package alone -- torch exports DFTI on Linux and no
MKL symbol at all on Windows -- and because what it buys is 10 to 35 per cent
on a 2D transform and up to 15 on a 3D one on an AVX-512 machine, less on
AVX2; `docs/developer-guide/internals/design/finufft-embedding.md` has the measurements.  The FFTW names
in the library are that interface's: the substitution BART plans with defines
its functions as `bartorch_fftwf_*` (`src/csrc/compat/fftw3.h`), so a plan
FINUFFT makes in MKL is executed and destroyed there.  The DUCC0
files FINUFFT compiles are each BSD-3-Clause or GPL-2.0-or-later and are taken
under the first.  Against the FINUFFT 2.5.1 wheel's FFTW build, on a 256^2
eight-coil radial set and a 128^3 volume of two million points, the transform
agrees to 2e-05 and the error against an explicit sum is the same to three
digits; `docs/developer-guide/internals/design/finufft-embedding.md` has the timings.

`FINUFFT_ARCH_FLAGS` is `-march=x86-64` on x86-64 and empty elsewhere, as
FINUFFT's own wheels are built.  That baseline is compiled into the library,
and on x86-64 Linux and Windows FINUFFT's CPU transform is built once more for
each level `BARTORCH_FINUFFT_SIMD` lists -- `x86-64-v2`, `x86-64-v3` and
`x86-64-v4` by default -- as a module beside it,
`libbartorch_finufft_x86_64_v3.so` or `.dll`.
`src/csrc/substitute/finufft.c` opens the newest module the processor runs,
without adding its names to the process, so its template instances, its DUCC0
and its C++ runtime are its own and cannot stand in for the baseline's; a
module that is missing or does not load leaves the baseline.  The modules are
FINUFFT's own targets compiled again, their sources and flags read off the
targets FINUFFT's CMake defines, with the arch flag replaced; a pin whose
targets stop carrying it stops the configure.  Most of the gain is already at
`x86-64-v2`: the transform takes 0.5 to 0.8 of the baseline's time in 2D and
0.8 to 0.9 in 3D, and v3 and v4 are within a few per cent of it on the one
processor measured.
`BARTORCH_FINUFFT_SIMD` in the environment, or `_finufft.use_simd`, picks a
level, and a plan keeps the level it was made at.

`BARTORCH_CUDA_ARCHITECTURES` sets `CMAKE_CUDA_ARCHITECTURES` for cuFINUFFT
as for BART's kernels.  cuFINUFFT at this pin does not compile for sm_90 with CUDA 12.0 (a vector `atomicAdd` it
takes for that architecture arrives later), so a CUDA build that includes 90
needs 12.1 or newer; the wheel is built with 12.8.

**One OpenMP runtime, and it is torch's.**
`cmake/openmp.cmake` defines `OpenMP::OpenMP_C` and `OpenMP::OpenMP_CXX` for
the whole build, BART linking the first and FINUFFT the second, and answers
FINUFFT's own `find_package(OpenMP)` through `CMAKE_FIND_PACKAGE_REDIRECTS_DIR`
so it cannot pick a runtime of its own.  On Linux the build links the
toolchain's libgomp, whose `libgomp.so.1` is also the name of the copy torch
carries in `torch/lib` from 2.7.1 on -- before that it had a hashed name,
hence the Linux floor in `pyproject.toml` -- so the copy torch has loaded
satisfies the library's `NEEDED` entry; the wheel is repaired with
`--exclude libgomp.so.1` and carries none, and `$ORIGIN/../torch/lib` is on
its runpath.  On Windows and macOS LLVM's runtime ends the process when a second
copy initialises (`OMP: Error #15`), and torch has already loaded one, so the
library is linked against a stub that names torch's and lists the entry
points clang calls: an import library for `libiomp5md.dll` made from
`src/csrc/compat/libiomp5md.def`, and a text stub for `@rpath/libomp.dylib`
written from the same list, with `@loader_path/../torch/lib` on the rpath.
`_lib._load` imports torch before it loads the library on every platform.  clang 19
and later end a dynamically scheduled loop with `__kmpc_dispatch_deinit`,
which the libomp in torch 2.3 to 2.5 does not export, so
`src/csrc/substitute/openmp.c` answers it inside the library and forwards to
the runtime's own where there is one; torch before 2.3 carries no libomp on
macOS, hence the platform floor in `pyproject.toml`.  macOS needs
`omp.h` to compile, which Homebrew's `libomp` provides; nothing links against
that copy.  `tests/test_openmp.py` runs threaded torch and threaded FINUFFT in
one process in either import order and reads the loaded images: one runtime
on every platform, and it is torch's, with no installed file changed.
`KMP_DUPLICATE_LIB_OK` is not used.

**Underneath BART's own tools the seam is `nufft_create`, not the gridder.**
`nufft.c` is compiled with `nufft_create`, `nufft_create2`, `nufft_get_psf*`
and `nufft_update_*` renamed, and `precond.c` with `nufft_precond_create`
renamed, so BART's own operator survives as `bart_nufft_*` and
`src/csrc/substitute/nufft_finufft.c` answers to the original names. What it returns is a
`linop_create` whose forward is FINUFFT's type 2 with a negative exponent and
whose adjoint is type 1 with a positive one, both scaled by one over the square
root of the voxel count. Nothing about gridding kernels or deapodisation has to
be matched, because FINUFFT does the whole transform, and every tool that
builds a NUFFT gets it: `nufft`, `pics`, `nlinv`, `moba`.

Density weights are a diagonal in k-space -- BART multiplies the transform by
them on the way out and by their conjugate on the way back -- so the operator
carries them itself, which is what lets `pics` take this path: it always
passes a sampling pattern. Weights that do not lie along k-space are declined,
and `bartorch_nufft_decline_text` says why; the counters say whether an
operator was built by FINUFFT or by BART, which is how a test asserts that a
tool ran on it rather than that FINUFFT was merely available.

**Nothing reaches BART's gridder without having been sent there.** An answer
an order of magnitude further from the transform and several times slower,
arriving with nothing to say so, is worse than no answer. So the substitution
installs itself the first time anything needs it -- a caller who has the
package does not have to ask -- and `nufft_create2` refuses whatever it cannot
serve, naming the reason. The substitution being switched off is a reason like
any other, which is what closes the case that used to be silent: the library
as it starts, before anyone has mentioned FINUFFT.

BART's own gridder is not reachable from the package's surface at all, and
nothing in the library opens it: `bartorch_nufft_allow_fallback` is set by
`_finufft.barts_own_gridder()` and by `use_in_tools(False)`, which are the
agreement check and the tests, and by nothing else.  The one way the
substitution can fail to install -- the agreement check disagreeing -- leaves
it closed, so what follows is a refusal naming the reason.  There is nothing a
caller can pass to end up on the gridder. A test that enters that block would carry it into the next test, so
`tests/conftest.py` puts the substitution back after every one.

The operator layer says what the tools say: `linop.NUFFT` takes the
weights and the subspace basis, because the normal is a point spread function
over both and a chain could not be. Anything it cannot express is another way
back to BART, so there is no separate FINUFFT operator beside it -- one
NUFFT that is FINUFFT's underneath, the way the tools are.

**A trajectory that varies across frames is one plan, not one per frame.**
Every axis the trajectory indexes is a sample of one transform and the rest
are separate transforms, so frames join the readout and the spokes in the
point set rather than splitting it. That is what makes a subspace fit: each
coefficient is transformed over the same raveled trajectory, and the basis is
a contraction on the k-space side of the pair -- `md_ztenmul` on the way out,
its conjugate on the way back, which is what `nufft.c` does either side of its
own gridder. The normal stays BART's, now built over the basis as well, so a
subspace `pics` still solves against a point spread function.

BART hands one of two k-spaces in -- `nufft` gives it a single coefficient and
`pics` gives it all of them -- so the operator carries both: `out_dims` is what
the caller sees, `grd_dims` what the transform pair works in. FINUFFT executes
on a transform's samples together, and BART's own order is already that unless
a sample axis sits above a batch axis, which frames do; a buffer in the
transform's layout stands between when it does. An image that varies along a
sample axis is declined, because that would need a transform per frame rather
than one plan over all of them.

**A point spread function is an adjoint transform of ones.** `nufft.c` builds
one by taking the adjoint NUFFT of ones over a doubled trajectory, and reaches
that transform through its own `nufft_create2`, which the rename sends to
BART's gridder along with everything else in that file. So `compute_psf`,
`compute_psf2` and `compute_psf2_decomposed` are renamed too and `src/csrc/substitute/psf.c`
answers to them: the same squared weights and basis, the same doubled grid,
shifts and decomposition, with the transform in the middle being whichever
`nufft_create2` answers. `nlinv`, `moba`, `noir/model2` and the
`psf` tool call these directly.

What that is worth is in the numbers. On the un-doubled grid of a 16x16
twelve-spoke trajectory, against the sum the function is defined by, BART's
own point spread function is 2.5e-02 out and this one is 6.9e-07 -- its
tolerance. On the doubled grid, where the function is properly sampled, the
two agree to 6e-04.

The decomposed one takes a set of frequencies at a time, each with its own
shifted trajectory and its own image. That is a stack of transforms rather
than one plan over frames, so it is always built the way BART builds it for
`lowmem`, which also holds one set at a time.

**The normal stays BART's convolution over a function computed here.**
`nufft.c` would compute its own from inside the file where the rename cannot
reach it, so `toeplitz_for` turns that off: `conf.nopsf` is the switch
`pics --psf_import` uses to bring a function in from outside, and with it set
BART grids nothing. What is left is to make the function -- `compute_psf2`,
whose transform is the substitution's -- and to store it the way the operator
wants, which `src/csrc/substitute/nufft_finufft.c` does over the dimensions the operator
worked out for itself, through `noncart/nufft_priv.h`.

Everything BART does with the function afterwards is still BART's, and every
way of storing it still works and costs no gridding:

| `--nufft-conf` | what it stores |
| --- | --- |
| (none), `lowmem`, `no-precomp` | the whole complex function |
| `decomposed-psf` | a set of frequencies at a time |
| `upper-triag-psf` | half of a Hermitian one, for a subspace |
| `real-psf` | its real part, as floats |
| `compress-psf` | the entries that are not zero, beside an index of where they were |

`operators_built()` returning zero for BART is the whole claim, and every
route to one of BART's operators increments it.

The mask a compressed function keeps is spread with FINUFFT's kernel too.
BART finds it by spreading the sampling pattern with its own, and that is the
wrong footprint once the function is FINUFFT's: what the mask has to cover is
where this function has signal. `spreadinterponly` is the spreading with
nothing after it -- no transform, no deapodisation -- so what comes back is
the kernel's own reach, on whichever grid it is asked for. Both libraries
carry the field, as `spreadinterponly` and `gpu_spreadinterponly`.

It is asked for the grid the mask lives on, one set of frequencies at a time:
the doubled grid decomposes into that many copies of the image, each carrying
the samples shifted by its own fraction of a cell, and a point any of them
reaches is a point the mask keeps. Doing it a set at a time is what keeps the
doubled grid from ever being allocated, which is the whole reason the
decomposition is there.

It cannot come off the function instead, which is the obvious thing to try.
A transfer function is nonzero over the whole grid: the adjoint transform
crops in image space after an oversampled FFT, which convolves in k-space,
and the deapodisation does not undo it. Measured on a 32x32 grid of 48
spokes, the fraction of it standing above a millionth of its peak is 100 per
cent, for BART's own gridder and for FINUFFT alike. So the mask is not a
question about magnitudes but about geometry -- which Cartesian frequencies
the trajectory reaches -- which is what a spreading answers and a threshold
does not.

The width it spreads with is the one the transform's kernel really covers.
`ns` is FINUFFT's name for its kernel width, counted in cells of the fine grid
it spreads on, and BART's `-w` is the same number for its own kernel. A kernel
of `ns` cells on a grid oversampled by sigma covers `ns/sigma` cells of the
grid underneath, and that is the footprint the mask needs -- BART says the
same thing as a width of K/2 at os 1 for a transform of width K at os 2. That
arithmetic is this library's own; what `ns` is, is FINUFFT's.

So `ns` is asked for rather than worked out. FINUFFT sizes its kernel from the
tolerance and the upsampling by a formula in its own `src/common/kernel.cpp`,
which it exports only as a C++ symbol over an internal struct, and which
cuFINUFFT does not export at all: a copy of it here would be a copy that goes
stale quietly. `fi_measure_width` spreads one sample with `spreadinterponly`
and counts what lands, which is the kernel, and the two libraries are asked
separately because nothing says they must agree. Going the other way -- the
tolerance that buys a width, which `-w` needs and so does the mask -- is a
bisection over the same question, with the published formula as a starting
guess and never as the answer.

The probe is a grid of 32 per transformed axis, made and freed per question,
and it has to carry the real number of dimensions: `ns` depends on them.
At a thousandth on a grid a quarter over it is 5 in one dimension and in two,
and 6 in three -- which is this library's own default, so a probe in one
dimension would answer the wrong question for a volume.

Both happen when an operator is built and never while one is applied: a
reconstruction of ten conjugate-gradient iterations and one of sixty make the
same eight FINUFFT plans, sixteen with a compressed function and eleven with a
width asked for.

The mask is planned with the tolerance and upsampling the operator was planned
with, not with the library's defaults, or a caller who set `-o` or `-w` would
get a mask for a kernel that is not the one they asked for.
FINUFFT refuses an upsampling of one and takes no width, so the width is asked
for as the tolerance that buys it: `fi_width` and `fi_tolerance_for` are that
formula both ways round, checked against what the library plans for every
tolerance from a tenth to a millionth at both upsamplings.

What it costs against BART's mask, in norm, from compressing:

| | 64^2, 64 spokes | 64^2, 128 | 128^2, 128 | 128^2, 256 |
| --- | --- | --- | --- | --- |
| this mask | 1.1e-02 | 5.1e-03 | 2.8e-03 | 1.4e-03 |
| BART's | 2.5e-02 | 1.5e-02 | 5.8e-03 | 3.3e-03 |

Two to three times less, everywhere the problem is posed well enough for the
comparison to mean anything. Far below that -- sixteen spokes across a 128
grid -- conjugate gradients wander and the difference between two
reconstructions says more about the conditioning than about either mask.

The oversampling of two the Toeplitz embedding needs is the grid, not the
kernel: `compute_psf2` asks for an image of 2N and the decomposition rewrites
that as 2^d grids of N, and FINUFFT's upsampling sizes its own fine grid
underneath, which is free. So the two can be set apart, and are. On a 32-grid
the function comes back as 4 sets of 32x32 -- (2N)^2 points -- at a quarter
over, at twice, at a tolerance of a hundredth, and from BART; what the
upsampling changes is how close it is, 8.9e-04 at a thousandth against
3.6e-03 at a hundredth. This is the same object `torchkbnufft` builds at
twice its image size whatever its `grid_size` is.

Accuracy is not what says the mask is in the right place: one that keeps the
wrong points but more of them reconstructs well too. The compression rate is
what says it. Given FINUFFT the kernel BART uses -- an upsampling of two and
a tolerance that buys ns = 6, covering the 3 cells BART's width of 6 at an
oversampling of 2 does -- the two masks keep 86 and 84 per cent of a 64-grid
of 64 spokes, 83 and 82 of a 128-grid of 128, 82 and 80 of a 128-grid of 48,
and 86 apiece on a card. Within rounding a width to whole cells, which is
where this one is the wider.

The same width off a different upsampling keeps the same points, which is the
other half of the check and the half that does not need BART at all: a
millionth at an upsampling of two and a thousandth at a quarter over both buy
a width of four, and both keep 88 per cent of that grid. A width of three
keeps 86 and a width of six keeps 91, so it is monotone in the width, as
nested masks have to be. A displaced one would not land there.

Only one kernel can be compared against BART, and it is BART's own. Its
`compute_psf_nufft_conf` starts from `nufft_conf_defaults`, so it computes its
point spread function at a width of six on a grid twice over whatever `-w` and
`-o` say -- and its Kaiser-Bessel table is one table for the process, so any
other width in the same command dies on `Kaiser-Bessel window initialized with
different beta`. BART's Toeplitz path is width-six-only by its own
construction.

Which is why the operator borrowed for the normal is asked for BART's own
grid and width and nothing else: the embedding needs the grid twice over,
anything else sends `nufft_create2` down a chained path that is not even the
same data underneath, and none of BART's kernel is evaluated anyway. Only the
transforms follow what was configured, which is the point.

Nothing here reuses a configuration it was not given. Six transforms in one
process at widths of three, eight, three, the default, eight again and three
come back at 2.0e-03, 4.0e-06, 2.0e-03, 4.6e-04, 1.4e-06 and 2.0e-03: every
repeat is the same number to every digit.

On a 64-grid of 64 spokes, what each kernel keeps and what compressing costs:

| sigma / os | ns | mask width | kept, this | kept, BART | cost, this | cost, BART |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | 2 | 84% | 82% | 2.4e-02 | -- |
| 2 | 6 | 3 | 86% | 84% | 1.4e-02 | 2.5e-02 |
| 2 | 8 | 4 | 88% | 86% | 9.6e-03 | -- |
| 1.25 | 4 | 4 | 88% | -- | 1.1e-02 | -- |
| 1.25 | 6 | 5 | 88% | -- | 9.6e-03 | -- |
| 1.25 | 8 | 7 | 93% | -- | 4.5e-03 | -- |

Two points of grid apart at every width, which is one rounding of a width to
whole cells and not a drift; the same to within a point on a card. BART has no
column at a quarter over because it has no point spread function there, and
none at a width other than six because of its own table. A tolerance for ns=8
at an oversampling of two is below what single precision reaches, so that
kernel is the end of the range rather than a result.

`zero-mem` is the exception that is not one: it is a parenthesised flag in
BART's own help, and its Toeplitz normal does not reconstruct in BART either
-- BART's own is nearly two from BART's own default. It is intercepted like
the rest and nothing more is claimed for it.

The normal applies no roll-off, which is what makes a function computed
elsewhere fit it at all. `nufft.c` folds the roll-off into the linear phases
only `if (!conf.toeplitz)`, and `toeplitz_mult` never reads `data->roll`: it
multiplies by the phases, transforms, multiplies by the function, transforms
back. So the whole deapodisation convention sits inside the function, put
there by whatever computed it -- FINUFFT deapodises with the kernel it spread
with, that lands in the function, and the transform pair beside it is the same
library. `data->roll` survives for the forward and the adjoint, which are not
BART's here and never run.

A^H A as one convolution against A^H A as two transforms differs by 1.2e-03 at
a thousandth and 2.1e-06 at a millionth -- it closes with the tolerance, which
is what says the function is the right one rather than nearly so. A roll-off
that did not match would be a smooth error of order one across the field of
view, and would not shrink when the transform is tightened.

The entry points that read the operator's internals -- `nufft_get_psf*`,
`nufft_update_*`, `nufft_precond_create` -- refuse on one of these rather than
read the wrong struct. `pics` only reaches them for `--psf_export` and
`--psf_import`.

A plan holds the coordinates by pointer rather than copying them, so each side
owns its own arrays and they are freed with the operator; the trajectory in
radians is kept once on the host, and a side copies it to wherever its plans
are.

**The normal operator stays BART's.** A^H A is a convolution, so a solve
applies it as one multiply against a point spread function rather than a
transform each way -- and `nufft.c` already computes that function, with
`compress_psf`, `decomposed_psf` and `lowmem` around it. So the substituted
operator asks `bart_nufft_create2` for BART's own operator over the same
trajectory and borrows its normal, while FINUFFT keeps the pair. Nothing is
reimplemented and nothing is added to the dependency list. `conf.toeplitz`
decides, so `pics --no-toeplitz` and `nufft -t` mean what they mean, and
`bartorch._finufft.normals_built()` says which of the two answered.

On a 256x256 eight-coil radial dataset of 401 spokes, against an explicit
discrete Fourier sum on one spoke:

| | forward | adjoint | error |
| --- | --- | --- | --- |
| BART | 70 ms | 130 ms | 3.6e-05 |
| FINUFFT, tolerance 1e-6 | 26 ms | 26 ms | 2.2e-06 |
| FINUFFT, tolerance 1e-4 | 16 ms | 16 ms | 1.1e-05 |

and `pics` over the same data, agreeing with BART's own reconstruction to
1.2e-03:

| | Toeplitz | forward and adjoint |
| --- | --- | --- |
| BART | 1.66 s | 6.44 s |
| FINUFFT | 1.06 s | 2.33 s |

**cuFINUFFT is the other side.** A plan records which of the two libraries
made it, and a CUDA build carries both.

Which library serves a transform is decided by where its arguments are, not by
where the trajectory is, because BART hands one operator memory on either
side: `pics` takes its first adjoint from the k-space it mapped and then
iterates on device vectors. So the operator holds a side per place -- a pair
of plans, the coordinates they point at, and the weights -- and builds one the
first time a transform is asked for there. Everything around the transform --
taking a trajectory component, rescaling it into radians, the scaling, the
weights -- goes through BART's own `md_` operations, which is what makes one
piece of code serve both. A callback reaches a device buffer through the CUDA
array interface (`src/bartorch/_buffer.py`), which is how a Python operator
sees one.

A tolerance below what single precision reaches at a size is planned at the
tolerance it can reach (`allow_eps_too_small`) rather than refused, which is
what asking for the most accurate transform means.

**`-o` is `upsampfac`, and `-w` is the tolerance read backwards.** How far
past the image the transform is computed on is the one gridding parameter both
sides spell the same way, so BART's `-o` is carried across wherever it is not
BART's own default of two; where it is, the library's own setting applies
(`_finufft.use_in_tools(upsampling=...)`, a quarter over by default).  Zero
leaves the choice to FINUFFT: a smaller grid buys a wider spreading kernel, and
which of the two costs more depends on how many samples fall on each mode. On a 160 cube with eight coils,
four coefficients and 3.5 million samples, an adjoint takes 6.7 s either way
but holds 1.29 GB rather than 1.45; at a quarter over it takes 13.2 s, because
at that density spreading is what the transform spends its time in.

A width has no field of its own -- FINUFFT sizes its kernel from the tolerance,

    ns = ceil( ln(tolfac / tol) / (pi sqrt(1 - 1/sigma)) + 1 )

with `tolfac = 0.18 * 1.4^(dim-1)` for a type 1 or 2, from FINUFFT's
`src/common/kernel.cpp` -- so `-w` is carried across by inverting it. Past
about seven grid points the kernel is no longer what limits a single-precision
transform and the tolerance it stands for falls below what one can reach, so
it is clamped there. BART's own operator cannot serve a second width in one
process at all: its Kaiser-Bessel window is built once and refuses a different
beta.

**Precision is the caller's to spend.** The default tolerance is a thousandth
(see *On a card*): that same 160 cube takes 2.1 s at a thousandth rather than
6.7 s at a tolerance an order below BART's own gridder, which is what makes it
fit on a laptop.
The setting is private (`_finufft.use_in_tools(tolerance=...)`); operators take
`oversampling` and `width`, and the tools `-o` and `-w`.  cuFINUFFT takes only
two, a quarter over, or the heuristic; `-o 1.5` plans on the host and fails on a
card.

`linop.NUFFT` is that transform reached without BART's tools, for
chaining and solving in Python, and it is FINUFFT's underneath like everything
else. A BART trajectory always carries three components, so whether a
transform is two- or three-dimensional is decided by whether kz is used, not by
the trajectory's shape -- which is also what says how many of an image's
trailing axes are spatial and how many are coils.

**A tool keeps the card where that is safe; an operator always does.** Two
things stand between a BART tool and the memory it was handed. The few entry
points that read an array element by element rather than through `md_` --
`estimate_im_dims` sizing an image from a trajectory, `estimate_scaling_norm`
taking a median of k-space -- are answered in `src/csrc/abi/host_reads.c` over a host
copy of that one array, which is what BART already does for its own virtual
pointers. What cannot be reached that way is a tool that allocates a temporary
of its own on the host and mixes it with its input: `nlinv` takes its
pattern from `anon_cfl`, `ecalib` sets `bart_use_gpu`
from its own flag. `md_` operations take the host path unless every argument
is on a device, and take it silently, so that is a segmentation fault rather
than a slower answer.

Which tools are which is a property of their own code, so `_ON_DEVICE` in
`_dispatch.py` holds only what has been run on a card and checked against the
host, and a test in `tests/test_cuda.py` runs every name in it. The rest are
given host memory and their result comes back on the card. On a 256x256
eight-coil radial dataset that is `pics` in 0.12 s rather than 0.25 s and
`fft` in 3 ms rather than 10 ms.

Whichever way a tool runs, what BART allocates for itself comes from torch on
the memory that tool was given: an output on the other side of the bus from
its input is the same silent host path.  It comes zeroed, as a new CFL file
does: `rof` and `tgv` start their solver from what the output already holds. BART also maps input files
copy-on-write and some tools write into them, so a tensor is cloned unless the
caller turns that off.

An operator reaches its arguments through BART's `md_` operations, which
dispatch on where a pointer is, so it takes a device tensor as it stands and
never writes its input: that path is zero-copy in both directions.

**Compilers.** BART is GNU C, and the difficulty is its nested functions.
Under clang they become Blocks, resolved by the vendored runtime on Linux and
by libSystem on macOS. Under GCC they become trampolines, and a trampoline on
the stack needs an executable stack, which glibc 2.41 refuses to `dlopen`; so
GCC 14's `-ftrampoline-impl=heap` is required and older GCC is rejected at
configure time. BART's own `NOEXEC_STACK` workaround does not help here: it
parses a trampoline layout GCC emits only for non-PIC executables, not for a
shared library. CI builds and tests with upstream BART's toolchains, GCC 14 on
Linux and clang on macOS, and with clang on Windows, whose Blocks come from the
vendored runtime.

**Windows** is LLP64: `long` is 32 bits, so BART keeps every extent, stride
and flag set in the fixed-width types of `misc/dimtypes.h` (`bart_dim_t`,
`bart_stride_t`, `bart_flags_t`, all 64 bits), and the ABI spells them
`int64_t` and `uint64_t`; `api.c` asserts the two agree, and
`tests/test_abi.py` holds the header to having no `long` and `show_config()`'s
`long=` to the platform.  The library is clang from MSYS2's CLANG64
environment: Blocks from the vendored runtime, linked in as objects because
clang declares it `dllimport`; everything the toolchain would bring as a DLL
linked statically; the Universal C Runtime official CPython uses.  OpenMP is
torch's: torch loads Intel's `libiomp5md.dll`, LLVM's runtime refuses to start
beside it, and the two share an ABI, so the library links against an import
library made from `src/csrc/compat/libiomp5md.def` and the loader binds it to
the copy torch has loaded.  A build without OpenMP there is refused unless
`-DBARTORCH_OPENMP=OFF` asks for it.  BART's POSIX gaps -- `getsubopt`,
C11 threads, `SIGSTOP`, `SIGPIPE`, `readlink` -- are patches on the fork, and
named pipes are off (`NO_FIFO`).  CPU only: there is no CUDA build on Windows.

The compiler's own runtime is linked statically on Linux, because otherwise
the toolchain's floor becomes the target system's: a GCC 14 build asks
`libgcc_s` for `GCC_14.0.0`, which no released distribution ships, and that is
a `dlopen` failure rather than a fallback. The library exports a C ABI and
exchanges no C++ objects with the process it is loaded into, so its libgcc and
libstdc++ can be its own. What is left is glibc, which the manylinux image
sets, and libgomp. A wheel built this way asks for `GLIBC_2.28` and nothing
else.

**Errors.** Every library entry point runs under BART's error catcher, so
`error()` inside BART returns an error code and its message, captured
through `vendor_log`, and never exits the process. A BART tool's text
output arrives the same way.

That includes assertions, which is how BART checks the arguments a caller is
most likely to get wrong. BART routes `assert` through `error()` only under
`USE_DWARF`, which also wants libdw and libunwind for backtraces; without it
glibc's `assert` calls `abort()` and a wrong shape takes the interpreter down.
`src/csrc/abi/api.c` answers `__assert_fail` instead, which needs neither the define
nor the libraries, and the symbol is hidden so it binds inside this library
alone.

The catch is a long jump, and a jump out of an OpenMP critical section skips
the call that leaves it.  BART parses options in one (`bart_getopt`, where an
unknown option or regularization term is raised) and loads every file in
another (`bart_file_access2`, where a missing input is); left held, either one
makes the next command to enter it wait for ever.
`src/csrc/substitute/critical.c` defines the runtime's entry and exit points
(`__kmpc_critical` and `__kmpc_end_critical` for clang, the four
`GOMP_critical_*` for GCC) hidden inside the library, forwards each to the
runtime the library is bound to, and keeps per thread the sections entered and
not yet left.  Both catch points -- `bartorch_command` and `guarded` in
`ops.c` -- leave whatever is still held once the catch returns.  A thread
entering a section it already holds leaves the stale one first, because BART's
own cleanup after a failed command runs on that thread before control is back
in the library.  Explicit `omp_lock_t`s are not tracked: BART destroys them
with the objects that own them.  `tests/test_core.py` runs a failed command
and then two good ones in a child process with a timeout.

## The operator layer

`LinearOperator` is the one operator class: two shapes, a forward, an adjoint,
a normal.  A subclass is defined either by `_create`, which builds one of
BART's operators -- `FFT`, `Diagonal`, `Sampling`, `MultiplySum`, `NUFFT`,
`NoncartesianSense`, `Callback`, `Compose`, `Add` -- or in Python by `forward` and
`adjoint`.  A BART-backed subclass says only which constructor makes it; the
lock BART is called under, the device it is built on, the handle's lifetime and
the tensors the handle holds by pointer are all in `_operator.py`, shared with
`NonlinearOperator`, which is built the same way.

Composition builds BART's composite rather than a Python chain, so a chain of
five applies as one call and a solver iterating on it never returns to Python.
A Python-defined operator joins through `_bart()`, which wraps its methods as a
`Callback` -- a new one each time, so the operator holds no handle that refers
back to itself.

`.H` is the exception that proves the rule: BART has no adjoint-of-an-operator
constructor, so `Adjoint` is the operator read the other way round rather than
a second handle, and applying it costs what `adjoint` costs. Only composing it
needs a handle, and only then is one made.

`NoncartesianSense` takes `coil_batch` and `fold_maps`, and each is a field of
the form the operator is built from, so a build reads nothing from process-wide
state.  The process-wide values (`_dispatch.set_coil_batch`,
`_dispatch.set_fold_maps`) are what BART's own tools read when they build a
SENSE operator, and nothing else.

## The encoding form

Every MRI encoding reduces to one expression, for coil `c`, encoding frame `t`
and sample `k`:

```
y[c, t, k] = sum_a  O[a, t](k) . T_t( I[c, a, t](r) . x[a](r) )(k)
```

`I` is the image-side element-wise factor -- the coil sensitivities, and a
contraction's spatial weights; `T` is the transform, one of an FFT on the
image's grid, a NUFFT over a trajectory, and a wave; `O` is the k-space
element-wise factor -- a pattern, a table of sampled phase encodes, a subspace
basis, density weights, a contraction's sample weights; and `sum_a` is the
contraction.  `linop/_form.py` is that expression as the library takes it, and
`struct bartorch_encoding` is the same record in C.

There is one executor, and it is parameterised by the form rather than written
once per encoding.  `bartorch_linop_encoding` is the only entry point that
builds an MRI encoding: `src/csrc/ops/sense.c` decides whether the coils can be
walked a slab at a time, holds the bank as maps or inflates it from kernels,
puts the contraction's terms around the transform, and asks `grid.c` or
`nufft_create2` for the transform itself.  What the four encodings differ by is
one `switch`.

**Composing in Python builds a description.**  Matching and lowering happen
once, when the operator is built, and each application is then one call into
the library.  `linop/_plan.py` holds both halves: `describe` reads a composition
of diagonals around an encoding back into chains and sums of them, `lower`
folds the factors into the encoding's form, and `materialise` builds BART's
plain sum of chains where they do not fit.

So `@` and `+` build nothing.  A composition works its shapes out from its
operands and defers, and the first thing that needs the handle -- an
application, `.H`, a solve, reading `.plan` -- is what offers the whole
description to the planner.  Lowering a product as it is written would see one
factor at a time and a sum of lowered terms is no longer a sum of chains, so
the deferral is what lets a caller write the terms themselves and get the
encoding a fit's coefficients would have given them.  `materialise` builds with
matching off, because it is the description's fallback.

What is a composition rather than an operator: off-resonance by time
segmentation, a phase per shot with the samples each shot took, and an echo
phase with a subspace basis.  Each is `sum_l diag(b_l) E diag(c_l)` over the
terms, written with `@` and `+`, and each lowers into one encoding whose
contraction is those terms -- one transform per term inside the coil loop,
which is what a per-frame image factor costs and all it costs.
`tests/test_plan.py` holds each against its sum written out with torch's own
transform, and against the plan it was meant to take.

Simultaneous multislice is the fourth, and it is the one whose sum does not
fit inside the sensitivities.  Each slice takes its own phase in k-space and
the slices add up after it, so the sets have to survive the multiply that
usually contracts them: with a slice phase in the form the coil images keep
the sets, the transform runs once per slice, and `linop_sum_create` adds them
up past the k-space factor.  The terms say which slice they are by picking it
whole on the image side, and `plan.contraction` is `slices`.

**A batch the sensitivities vary along is inside the operator.**  Independent
slices, each with their own maps over one trajectory, are
`(nz, 1, c, y, x)` -- a batch axis in front of a sets axis, which is written
even where there is one set, so that `(3, c, y, x)` is three sets and
`(3, 1, c, y, x)` three items.  The torch layout puts such an axis above the
coils, and `bartorch_linop_blocks` applies one operator to every block, so
this one cannot be a block: it is a dimension of the operator instead, the
slowest BART has (`_layout.SENS_BATCH`), which costs the encoding axes one
free dimension.  `sense_output_from` places the coils above every axis of a
block that is *not* one of these, and the samples are copied by the whole's
own strides rather than a block's, so an axis slower than the coils lands
where it belongs.

Off a grid the trajectory is shared, so the batch is one of the axes it does
not index -- which is what FINUFFT's `ntrans` is for, a batch of transforms
against one point set.  It costs one plan rather than one per item.  The
trajectory's own dimension vector therefore does *not* carry the batch, while
the image's and the samples' do: saying the trajectory varies across it would
make it a sample axis the image varies along too, which is a transform per
frame and declined.

On a grid, under the wave front and off the grid alike, each item answers
exactly what its own operator would.

Picking a slice whole is the only image factor the sets can carry.  An image
factor is applied to the coil images, where `md_ztenmul2` has already
contracted the sets, so a weight that differs between them has nowhere to go
and is left to the sum of the terms with `plan.contraction` saying `chained`.
Fusing it would be fusing a wrong answer, which is the one outcome worse than
a slow one, and a test holds it chained.

**The chosen plan is never silent.**  A fallback answers with the same numbers
several times slower, so it is reported rather than left to a timing.  `A.plan`
names the transform, the factors on each side, the contraction, what is
streamed, how the normal is applied, and which executor ran it --
`plan.executor` read back from `bartorch_encoding_counter` after the build, not
worked out a second time in Python.  `plan.fused` is false for a form the slab
loop could not take and for a sum of terms left chained.  The counters also
record the loop's applications, which is what a card test asserts.

**A backward pass is the adjoint, not the transpose.** Torch stores conjugate
Wirtinger gradients: what it wants back for `y = A x` is `A^H g`. The near
miss is silent and a real-valued test would never see it, so
`tests/test_linop.py` compares against torch's own gradient for a
multiplication torch can do, and asserts that the transpose would have
disagreed.

**`deepinv` is an adapter, not a base class.** `bartorch.interop.to_deepinv(A)`
returns a real `LinearPhysics`, whose class is built the first time it is asked
for, so deepinv is an optional extra and nothing else imports it. Inheriting
instead would put that import in the path of every operator and tie releases
here to releases there. The wrapper's own work is `deepinv`'s batch axis,
which a BART operator does not have, and `A_dagger` as `optim.cg`.

It is required only for the deepinv algorithms that evaluate a physics: its
samplers, and the losses defined in terms of the forward model. A denoiser is
an `nn.Module` called as `net(x)` or `net(x, sigma)` and is accepted by
`priors.ImplicitPrior` directly; a supervised loss or a metric takes a
reconstructed tensor and a reference and refers to no forward model; a loss
that does evaluate one is written over the operator, which is already a
callable with an adjoint. `bartorch.learning` imports no deepinv.

**No training loop is written here.** Loops, checkpoints, early stopping and
mixed precision belong to `lightning`, datasets, augmentation and patch
sampling to `torchio`, and losses and metrics to `monai`, `deepinv` and
`torchmetrics`. None of them represents this package's data -- complex images
carrying frames, contrasts or subspace coefficients in front of their spatial
axes, reconstructed by an iteration from data on the host -- so `learning/`
holds what sits between them: a network for that data (`UNet`, factorised
over a frame axis, conditioned on the iteration, the noise level and a class),
the complex-to-channel layout (`ComplexNet`), patchwise execution on a device
of an image held on the host (`Patchwise`), the partition of the samples for
self-supervised training (`split`), the spread of randomised reconstructions
and its conformal calibration (`moments`, `calibrate`), and in
`learning/_training.py` a `LightningModule` for the three training stages and a
`torchio` transform that respects complex values.  `_training.py` is the only
module importing `lightning` and `torchio`, which the `learning` extra
installs.

A network is where the host-resident rule of the operators is kept on the
learned side: `Patchwise` moves patches to the card and back, at inference on a second stream so that the copies of one chunk run while the network computes on another, and its network
back to its device if a trainer moved it, so the Lightning module leaves the
batch where the dataset put it (`transfer_batch_to_device`).  Mixed precision
is chosen per card, bfloat16 where it exists and float16 on a T4, which has
none.

`ImplicitPrior(net, spatial=...)` converts between a network
taking real `(n, channels, *spatial)` planes of order unity and an image here:
the spatial axes are retained, the axes in front of them are folded into the
network's batch axis, the complex values are laid out as real planes, a plane
is replicated where the network takes three channels, and each image is scaled
to unit peak modulus around the call. `Unrolled` applies one of `optim`'s blocks repeatedly, and `as_real` and
`as_complex` convert to and from the leading channel axis a
`torchio.ScalarImage` and a convolution both require.

`Unrolled` also carries the two strategies that make a deep stack trainable,
neither of which changes the value computed: `detach=True` starts each
iteration from a detached state, which together with a loss on each image
yielded by `steps()` is greedy per-iteration training, and `checkpoint=True`
retains the states between iterations and recomputes the interior of a step,
giving the end-to-end gradient at the memory of one step. These are the stages
in which a fully three-dimensional unrolled reconstruction is trained (Urman et
al., Magn Reson Med 96(5):2516-2529, 2026); `optim.FixedPoint` is a third
alternative, with no iteration count to unroll. The memory is dominated by the
denoiser: the backward pass of an operator is a further application of that
operator and stores nothing growing with the iteration count.

**A denoiser may be applied on a domain other than the image.**
`ImplicitPrior` accepts the `transform` a BART term carries, the `G` of
`g(G x)`, so that the alternating-direction and primal-dual iterations split
the variable at `Gx`, introducing one auxiliary variable and one dual variable
per term and adding `G^H G` to the x-update, and the denoiser is applied on the
codomain of `G`. This accommodates a prior learned in another representation:
contrast-weighted images obtained from subspace coefficient maps, denoised by a
network trained on weighted MRI. Half-quadratic splitting cannot express it,
since it carries a single quadratic penalty and no dual variable, whereas ADMM
admits a sum of terms each with its own `G`.

**A step may depend on the iteration.**  `ImplicitPrior(sigma=[...])` is a
schedule of noise levels and `ADMMBlock(rho=[...])` one of penalties, the last
value repeated past the end; the blocks tell an `ImplicitPrior` the index
through `_prox`, and with `step=True` it hands the index to the network, which
is how one set of weights serves every iteration of an unrolled stack.  A
change of `rho` rescales the scaled duals by the ratio of the old value to the
new, so the unscaled ones carry over.  Either schedule makes each step a
different map, and `optim.FixedPoint` refuses it.

## The command line

`bartorch` is a console entry point, and it takes the arguments `bart` takes:
a script that calls `bart` runs against it with the name changed, and needs no
BART installation of its own.  `cli/_argv.py` reads BART's own command line --
the grammar is `misc/opts.c`'s and what each flag means is the catalogue's, so
there is no second list of flags here -- and `cli/_apps.py` says which commands
an app answers and what each of their flags means to it.  Everything else runs
as the command, in this process, through the same `bartorch_command` the tools
use.

An app answers `pics`, `mobafit` and `moba`, and either route writes the
files the command writes, in its layout and units.  `pics` is held to the
bits: its app configures BART's own iteration over BART's own operators, and
`tests/test_cli.py` holds six command lines through the app route against the
same six through the command route with `numpy.array_equal`.  `mobafit` and
`moba` are held to a tolerance, because their apps fit BlochSim's models in
BlochSim's bounded parameterisation: the same minimum reached by a different
path.  `cli/_apps.py` writes BART's closed forms in BlochSim's variables --
`-T` `(M0, R2)` as a multi-echo decay, `-I` `(M0, R1, c)` and `-L`
`(Mss, M0, R1s)` as an inversion recovery with its efficiency free, `-G`'s
water and fat as a complex amplitude with a fat fraction and phase, `-D` as
BlochSim's diffusion decay and `-M` as its Lorentzian lines -- and
converts the named maps back into rates in 1/s from times in seconds, and
`moba`'s amplitudes into the units of the data scaling the command applies.
Measured on the test phantoms, `mobafit` agrees with the command to 1e-05 of
each coefficient's peak and `moba -T -l2` to 5e-03 in R2, and both with the
rates the data was made from.  `cli._route` is what says which route ran.

`moba`'s `-P`, `-G`, `-D` and `--bloch` each carry a map the command keeps
smooth -- B1 for `-P` and `--bloch`, B0 for `-G` and `-D` -- and the app keeps
it smooth the same way: the map is the Sobolev weighting of a variable,
`linop.Sobolev` over `linop_noir_weights_create` with the command's own `a`
and `b`, passed as `apps.moba(smooth=...)`.  `-P` is the Look-Locker model in
the flip angle, `-G` BlochSim's water and fat multi-echo model over the coil
images the command scales to a norm of a hundred, `moba -D` an echo train
after each inversion time -- the inversions along `TE_DIM`, the echoes along
`CSHIFT_DIM` -- as BlochSim's inversion-recovery multi-gradient-echo model,
and `--bloch` BlochSim's FLASH simulator, after an inversion or not, in
`(R1, M0, R2, B1)`.  `-P` agrees with the command to 4.4e-03 in the flip angle
and `--bloch` to 2e-03 in R1 and B1 on BART's own IR-FLASH test case; `-G` and
`-D` are held to the rates the data was made from, R2* to 1e-03 and B0 to
0.01 Hz, because the command does not converge on those phantoms without its
parameter scaling.  With the coils estimated, only an amplitude times the coils
is determined, and the two routes split it differently by a smooth factor the
coils absorb; so a test holds the product, or the amplitude combined with the
coils the data was made with.

What a route cannot express exactly goes to BART: an argument the reader does
not express sends the whole command line there rather than being ignored,
because the command declared it.  That includes `-i`, which counts
Gauss-Newton steps over BART's own coefficients and would stop a bounded fit
short; `moba`'s `-C`, which counts FISTA iterations rather than conjugate
gradients; `moba`'s default `-l1`, a wavelet term on the maps the app does not
carry; `mobafit`'s separate water and fat decays (`-m 2`), whose two rates the
bounded fit does not separate, its phase and simulation models, and `-M`
without a start; `moba -G -m 2` and `-G -r`, and `moba -D` below `-m 6`, which
is a gradient-echo model on another layout; a `--bloch` balanced SSFP train,
whose T1 and T2 overshoot from the command's start on BART's own IR-bSSFP test
case and have not settled after twenty steps, and a `--bloch` B0 map, slice
profile, spin or spoke average, or held R1 or M0; and anything off a grid.

An input file that is not there is the one thing the command line names itself.
An app reads its inputs in Python, where a missing one is an exception rather
than an exit code, so `cli._missing` checks the names against the filesystem
before either route runs, and a missing input is reported the same way
whichever route would have served the command.

Help is the catalogue's, because BART answers its own by calling `exit`, which
in this process ends the interpreter.

## Nothing here is an algorithm

The rule the whole package is under: everything is a wrapper around BART,
except the substitutions that exist to be faster than it -- FINUFFT and
cuFINUFFT under `nufft_create`, the coil-slab SENSE operator, the normal
operators beside them. Anything else written here would be a second
implementation that drifts, and a result that is nearly BART's is worth less
than no result.

Signal simulation is the exception in the other direction: it is BlochSim's,
not BART's.  `bloch`, `epg`, `sim`, `signal`, `mobasig`, `pulse` and `seq` are
private, because what a command returns is a curve and what a fit needs is a
model -- a forward it can differentiate, with bounds and a starting state --
which is what `nlop.SignalModel` is over `blochsim.ModelOperator`, or over any
object with the same value, derivative and adjoint products.  The
commands stay reachable through `_call.build` so a test can pin BlochSim's
physics against BART's: its closed forms in `tests/test_signal_models.py` and
`tests/test_nlop_blochsim.py`, its Bloch simulation -- FLASH, balanced
SSFP, each after an inversion, and CEST, over up to five pools -- in
`tests/test_sim_blochsim.py`, and its extended phase graphs -- every sequence
`epg` plays, with the derivatives it returns -- in `tests/test_epg_blochsim.py`.

`optim.pocs` is the other iteration that is not a least-squares solve: one
sweep of a list of projections, applied in turn and in place, which is the
whole of `italgos.c`'s `pocs` -- it takes no step size, keeps no momentum and
reads no residual, and `iter2_pocs` is handed an `xupdate_op` that `pocs`
never calls.  What the sets are belongs to the projections, so `apps.pocsense`
builds the application's three out of `linop.Sampling`, the range of a
`linop.CartesianSense`, and a `priors` term conjugated by the transform
between the samples and the coil images, and `tests/test_apps.py` holds a
fully sampled phantom to be a fixed point of them and an answer to lie in the
range of the coils.  The odd grid is what decides how the sparsity projection
is written: there the modulation is a phase rather than a sign, so the scaling
has to ride in the same array BART puts it in rather than in a second
multiply, and the multiply itself has to be BART's `md_zmul2` and `md_zmulc2`
-- a `linop.Diagonal` and its adjoint -- rather than torch's.  A complex
product computed with a fused multiply-add does not round where two multiplies
and a sum round, which is a difference an Apple Silicon runner shows and an
x86 one does not.

`apps.mobafit` is where that decision shows on the surface, and the one place
the rule bends.  It fits a model that is BlochSim's, so it answers in named
maps in their own units rather than in a stack of BART's coefficients, and it
and `apps.moba` are the apps not held to their commands' bits.  Its method is
not the command's: with no encoding the linearized problem is block diagonal,
one small system per voxel, so it is Levenberg-Marquardt with each voxel's
system solved directly, its own damping and its own acceptance.  The command's
conjugate gradients over the whole image converge at the pace of the
worst-conditioned voxel and stop with those voxels still pulled towards the
Tikhonov reference; on a multi-echo decay with a noise-floor offset, a
thousand voxels, that is a 6 % median error in T2 in 8 s against 2.4 % in
1.2 s.

So `priors/` computes nothing, and the iterations write out only their
steps: the proximal steps, one block each in `optim/_blocks.py`, and the
Gauss-Newton step, `IRGNMBlock` in `nlop/_irgnm.py`, whose operators -- the
model, its adjoint derivative and `norm_inv`'s inverse -- are BART's.  Each is
held to the library's bits (`tests/test_optim_iterators.py`,
`tests/test_nlop_irgnm.py`) and looped by its solver.  Conjugate gradients go
to `bartorch_solve`, which configures BART's iteration exactly as
`pics` does. A term fills
the table `opt_reg_configure` reads -- which kind, over which axes, with what
weight -- from an object rather than from a `-R` string, and holds the
proximal operator and the transform BART makes of it. The solver is handed
those, not a description to rebuild from, so solving twice with a term builds
nothing the second time. The letters are BART's own, and a test holds every
one this package offers against `grecon/optreg.c`, because a term BART does
not know is answered with `error()`.

Three of BART's terms cannot be built alone: TGV and the two infimal
convolutions extend the optimisation variable, and what they add is counted
across the whole set (`ropts->svars`, and the assertion at the end of
`opt_reg_configure`).  `bartorch_solve` configures the set itself when one is
present, so `pics` takes them.  `optim.ADMMBlock` and `optim.PRIDUBlock`
ask `bartorch_prox_set_create` for the same set and walk the image followed by
the unknowns, with the encoding chained onto an extract of its front as
`pics.c` chains it.

**Two habits of BART's arithmetic** decide whether a loop written out in
`optim/_blocks.py` answers with the library's bits, and both are easy to
undo by accident.  Every scalar is a C `float` unless the library declares a
`double`, and a scalar worked out in a double and rounded once at the end is a
different number.  And a vector is scaled by a coefficient rather than divided
by its reciprocal: `chambolle_pock` works out `1 / sigma`, `1 / (1 + sigma)`
and `-sigma / (1 + sigma)` once, in a double, and rounds each to a float;
dividing the tensor instead agrees while `sigma` is where `pics` starts it and
stops agreeing once the adaptive step has moved it.  `_single`, `_norm`,
`_ravine` and `_formula` are where that is kept.

**The order costs nothing.** A C-order tensor of shape `(a, b, c)` and a BART
array of dims `[c, b, a]` are the same bytes, so the boundary reverses the
dimension vector and hands over `data_ptr()`; an operator never copies. The
one copy is defensive and only for tools: BART maps its inputs
copy-on-write and some tools write into them, so `dispatch` clones unless
`_dispatch.set_copy_inputs(False)` says not to.

 `pics` turns its arguments into three things
and hands them to `lsqr2`: the proximal operators its `-R` strings name, the
algorithm its solver flag chooses, and the encoding. `src/csrc/ops/iter.c` does the
same with the same functions, in the same order, over an operator assembled
here. The loop runs where `pics`'s does, and an operator BART built is handed
over as it stands rather than wrapped, so there is no crossing per step --
`tests/test_solve.py` asserts both: one call into the library however many
iterations it runs, and `_bart()` returning the operator itself.

**And it is exact end to end.** `pics` does work around its solve, and an
assembled reconstruction does the same work in Python: the sampling pattern
applied to the k-space, `ifftmod` on it, and the scaling `pics` estimates
unless `-w` says otherwise, which is `optim.data_scaling`. What is left is what
`italgo_config` is handed, and three of those the tool fills in rather than
BART: the 0.95 step of its proximal-gradient iterations, the random cycle
spinning it does unless `-n`, and PRIDU's `sigma_tau_ratio`.
`tests/test_solve.py` holds nine configurations of `pics` against the
assembly with `torch.equal`, and they are equal.

Off a grid nothing is bit-exact, the tool against itself included: FINUFFT
spreads over threads and sums in the order they finish in, so two `pics` calls
over the same data differ by about 6e-07 of the peak.  So a comparison there is
to round-off and not to the bits, which is what `tests/test_apps.py` asserts --
holding the threads down to buy an equality would be measuring the thread count
rather than the arithmetic.

One thing is not bit-exact and cannot be: `-e` estimates the largest
eigenvalue by a power iteration whose starting vector comes from BART's
process-global generator, so a solve here and a `pics` call in the same
process start it from different places. They agree to the power method's own
convergence. A fresh `bart` process starts that generator from a constant,
which is why the tool agrees with itself across runs and not across calls.


```sh
./scripts/run_tests.sh              # build into build/local, regenerate, run it all
./scripts/run_tests.sh tests/test_solve.py -k pics    # anything else goes to pytest
./scripts/run_tests.sh --rebuild    # after a source file moves; CMake caches the list
./scripts/build_docs.sh             # the reference, warnings as errors
pip install -e .                    # the same build through scikit-build-core
pip install -e . --config-settings=cmake.define.BARTORCH_CUDA=ON   # with device code
python scripts/check_device.py      # everything a card can answer that a host cannot
python scripts/gen_catalogue.py     # after a submodule bump
python scripts/gen_abi.py           # after changing the C header
./scripts/lint.sh                   # what the lint workflow runs
./scripts/lint.sh --fix             # format, and apply what ruff can fix itself
```

What `run_tests.sh` does by hand, for when it is in the way:

```sh
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=Release && cmake --build build/local -j
BARTORCH_LIBRARY=$PWD/build/local/libbartorch.so PYTHONPATH=src pytest tests/
```

Three things a fresh checkout needs before that first line works, each of
which fails with a message that does not say which:

* **A compiler that puts BART's nested functions on the heap.** GCC 14 or
  newer, for `-ftrampoline-impl=heap`, or clang -- `cmake -DCMAKE_C_COMPILER=clang
  -DCMAKE_CXX_COMPILER=clang++`. CMake says so and stops; GCC 13 is not enough.
* **OpenMP for whichever of those it is.** `libomp-dev` beside clang on
  Linux, and `brew install libomp` for the header on macOS; without it the
  build stops unless `-DBARTORCH_OPENMP=OFF` asks for a single-threaded one.
* **Network access on the first configure**, for the xsimd, POET and DUCC0
  FINUFFT's CMake fetches; `CPM_SOURCE_CACHE` keeps them for the next build.

With those, and `pip install torch numpy scipy pytest`, the suite is green
apart from the CUDA tests, which skip without a card. `pip install mkl
deepinv` covers the rest: the FFT tests that assert MKL planned, and the
``LinearPhysics`` adapter.

## Tests

A numerical test pins BART against something outside BART: numpy's FFT, an
explicit discrete Fourier sum, a closed-form signal, an adjoint identity. A
test that compares BART to BART proves nothing.

## On a card

`scripts/check_device.py` walks the device path in dependency order, each
check independent and naming its own reason, so the first failure is the thing
to fix. On an RTX 4060 Laptop, CUDA 12.8, all nine pass: `fft` against numpy
to 1e-07, the NUFFT against an explicit discrete Fourier sum to 6.7e-04 on the
host and 6.9e-04 on the card, the two agreeing with each other to 7.5e-04, and
`-g` changing nothing that the device pointers had not already decided. Those
three are the tolerance the plans are made with, not a floor anybody hit: a
thousandth by default, and the checks are held to a small multiple of whatever
is in force rather than to a number of their own.

On a 256x256 eight-coil radial dataset of 401 spokes, best of five, `pics`
takes 0.17 to 0.25 s on the card with the point spread function and 0.11 to
0.28 s with the transform pair -- each inside the other's scatter -- against
2.2 to 2.4 s and 3.1 to 3.8 s on the same machine's host. The pair is cheap
enough on a card that halving the number of transforms stops being worth
measuring; on the host the point spread function is still worth about half the
time. This is a 45 W laptop card, so a run measured cold and one measured
after the clocks have dropped differ by more than the two normals do.

More than one BART stream makes no difference that measurement can resolve:
one, two and four streams reconstruct in the same sixth of a second, and the
spread between them is smaller than the spread between repetitions of any one
of them. What BART holds on the card is what `bartorch.use_cuda_memcache`
decides for an operator -- 34 MB against nothing on that dataset -- and
nothing at all for a tool, because BART's `main` clears the cache when a
command ends.

The default transform is a thousandth on a grid a quarter over, because a
reconstruction is held to its data rather than to its transform. Two
exceptions: a caller who names an upsampling gets it -- `nufft_conf_s` carries
two as BART's own default, so zero is what says nobody asked, and BART gets
its two back before it sees the conf -- and the tools that calibrate before a
reconstruction is attempted (`nlinv` and `ncalib`, in `_CALIBRATES`)
run at FINUFFT's own tolerance on the textbook grid, which costs a few
megabytes at the resolution they fit sensitivities at.

Every BART entry point that builds a NUFFT is served: `nufft` forward,
adjoint, inverse and Toeplitz, `pics` with and without a pattern,
`nlinv`, `moba`, `ncalib` and `linop.NUFFT`, on the host
and on the card, with BART's own gridder built zero times. `nlinv` and the
network models build theirs against dimensions alone and hand the trajectory
over afterwards, which is why `nufft_update_traj` installs one rather than
refusing.

## Conventions

Shapes are C order; a BART dimension vector is the reversed shape. Wherever
BART takes a bitmask or a dimension number, Python takes axis indices, and
index sets that are not axes (channels, parameter maps) are tuples too; no
public argument takes a bitmask or a `-R` string. Hand-written wrappers
convert their own; derived wrappers and what a curated one passes through by
name follow `_call.TRANSLATED`, and `test_tools` fails on a dimension-like
argument that is in neither. The reference commands `pics`, `wshfl` and `moba` in `_reference.py` take
`bartorch.priors` terms, serialized by `Regularizer._argument`. A flag's value can be an
array rather than a number -- `pics(kspace, maps, t=traj)`, `-p` for a
sampling pattern, `-B` for a basis -- and is registered and copied like any
other input. BART's `fft` tool is
unnormalised unless asked for the unitary form; the `linop.FFT`
operator is unitary. `nufft` output is scaled by one over the
square root of the image's voxel count, with a negative exponent.

Write for someone reading the code as it is now. No text about what the code
used to be. Docstrings follow *Documentation* below.

## What is not done

Optional outputs of derived tools: a derived wrapper returns the outputs BART
requires, and an output BART marks optional is returned only where a hand-written
wrapper adds it (`return_eigenvalues`, `return_sensitivities`, `return_matrix`,
`return_covariance`).  BART's other operator constructors --
resize, transpose, sum, finite differences, wavelets, exponentials and the rest
in `linops/` and `nlops/` -- which would let an application assembled here stay
one BART operator.  `ictv`, which fails inside BART for every input
(`ictv.c:97` reshapes the wrong side of an operator).

`signal -C` is guarded rather than fixed.  `ir_multi_grad_echo_model`
(`simu/signals.c:461-467`) fills `(N / NE) * NE` entries of the `N`-entry
stack array `signal.c:234` leaves uninitialized, and `get_signal` averages all
`N` of them into the output; without `-m` at all, `NE` is BART's `-1` and none
of it is written.  What comes back is finite stack memory.  `_call`'s
`_PRECONDITIONS` refuses those combinations before the command runs, which is
where any further "BART does not define this" case belongs.

A CUDA build on Windows.

A tool that takes device memory as it stands. BART guards the host reads that
would break -- `estimate_im_dims` copies to the host when it is handed one --
for its own virtual pointers, not for a raw device pointer, so the route in is
`src/csrc/abi/memcfl.c` handing BART a `vptr_wrap_cfl` rather than the pointer itself,
and then finding out which of BART's guards are complete.

Two of mrtoeplitz's ideas have no route in from here: a transfer that stays on
the host and is streamed across in chunks, and bfloat16 transfers, which halve
what crosses the bus. Both are decisions about how the point spread function
is stored, which lives inside `nufft.c`, so neither is reachable by
substituting an entry point -- they would need a BART edit or a normal
operator written here. The seam is one function: `toeplitz_for` in
`src/csrc/substitute/nufft_finufft.c` decides what the operator's normal is, and an
mrtoeplitz kernel behind a host callback would go there. What BART does have
is `compress_psf`, `decomposed_psf` and `lowmem`, and its own overlap:
`bartorch.set_cuda_streams` sets `cuda_num_streams`, which is what puts BART's
transfers and its arithmetic on different streams.

A Cartesian trajectory axis costing no set of frequencies of its own.  BART
doubles and decomposes the axes in `conf.flags` and nothing else per axis
(`conf.decomp` is one boolean for all of them), and `flags` is also what
`nufft_create2` checks the sample count against -- so an axis taken out of it
to skip the doubling is an axis BART then measures the image by, and refuses.
`conf.cfft` has the right shape but wants the axis to be a k-space axis of the
data rather than a component of the trajectory.  So it needs the samples
lifted out of the raveled point set, or a BART edit.

An image that varies along an axis the trajectory indexes: one plan per item,
which the substitution declines.  A stacked normal kernel for per-item
trajectories would need those plans as well as the stack.

Routing BART's device allocations through torch's allocator is a further step:
`mem_device_malloc` takes the allocator as a parameter, so replacing
`num/mem.c` would do it without a BART edit.

## Documentation

`docs/developer-guide/internals/documentation.md` is the authoritative documentation guide for both contributors and agents. Read and follow it before creating or substantially modifying documentation, docstrings, examples, tutorials, or explanatory material.

Treat its distinction between API reference, gallery examples, conceptual explanation, and tutorials/how-to guides as a requirement. Do not transfer the prose style or level of exposition of one documentation type into another.

Project-specific terminology and conventions take precedence over generic examples in the guide.

When modifying existing documentation:

* verify substantive semantics against implementation, tests, authoritative upstream specifications/libraries, and literature where appropriate;
* do not treat existing prose as authoritative;
* preserve technically good documentation and avoid unrelated stylistic churn;
* flag unresolved semantic discrepancies rather than guessing;
* when useful material is in the wrong documentation type, move or develop it in the appropriate location rather than automatically deleting it.

When auditing or refactoring documentation, explicitly check for conversational or literary LLM prose, paraphrastic replacements for established technical terminology, personification, taglines, code narration, and technically imprecise attempts at accessibility.

After substantial documentation work, build the documentation, run relevant documentation tests/examples, and inspect the rendered output.

The documentation is in six sections, in this order in the sidebar, each with
a landing page whose table lists its pages, and a page belongs to whichever it
is:

| Section | Directory | What is in it |
| --- | --- | --- |
| User guide | `docs/user-guide/` | One page: supported platforms, installation from wheels, getting help; nothing conceptual |
| Developer guide | `docs/developer-guide/` | One page: install, repo structure, linting, naming, docstrings, testing, documentation builds, pull requests, releases, compatibility; internals holds source builds, maintenance, layout, the BART fork, documentation rules and terminology |
| Explanations | `docs/explanations/` | The concepts: execution model, data layout and the conversion of data into it, inverse problems, encoding, non-Cartesian sampling, nonlinear models, differentiation, learned reconstruction |
| Examples | `docs/examples/`, `docs/gallery/` | The Examples, Course and Tours pages in `docs/examples/`; the executable scripts in `docs/gallery/`, rendered by sphinx-gallery into `docs/auto_examples/` |
| API reference | `docs/api/` | One page per public module, listing its objects in tables |
| Misc | `docs/misc/` | License, related projects, citation |

The API pages carry human-written tables whose first column is an `{obj}`
role and no `autosummary`.  `docs/api_objects.py` collects those tables into
`docs/api_objects.rst`, an `:orphan:` page outside the navigation, and its
autosummary writes the per-object pages under `docs/generated/`; both are
build products and untracked.  The class template documents a class's own
members and those it inherits from private bases, and links the first public
base for the rest.  `tests/test_docs.py` holds every public name to a table
row and every table row to a public name; `tests/test_docstrings.py` holds each
documented default to the signature.

The first numbered sections under `docs/gallery/` are a course read in order:
each lesson has a short introduction, learning objectives and previous/next
continuity.  The sections after them are Tours and stand alone: each opens with
its objective and a prerequisites line naming the course lessons it assumes, and
has no previous or next reference.  The Course is the shortest coherent path
that gives a new user the framework's core mental model and enough practical
competence to work independently.  Tours are useful applications, advanced
branches or specialised workflows that are not necessary for that core
competence.  `docs/examples/index.md`, the Examples page, leads to the Course
and Tours pages beside it without repeating their tables; `course.md` and
`tours.md` carry the tables and the hidden toctrees over the example pages, and
`tests/test_docs.py` holds them to `GALLERY_SECTIONS`.

Figures use `docs/gallery_style.py`; no script sets font sizes or DPI.  A
complex image is drawn with `gallery_style.domain` and keyed with
`gallery_style.phase_bar`.

An example is a Python script under `docs/gallery/<section>/`, named
`NN-title.py`, whose module docstring becomes the page and whose numeric prefix
orders it within its section. A section is a directory with a `README.rst`
holding its heading and a paragraph stating its aim; the packages it needs
beyond the common ones are named on the Course or Tours page.  `docs/conf.py`
lists the sections in the order a reader meets them.
`docs/gallery/README.rst` is the header of the gallery's root, which
sphinx-gallery writes to `auto_examples/index.rst` as an `:orphan:`, so the
gallery adds no navigation of its own; each section page is sphinx-gallery's,
with the section's paragraph and thumbnails.  The sidebar reads Examples,
Course or Tours, example (`max_navbar_depth` 3), through the toctrees of
`docs/examples/`. Code that is not about this library -- figure
layout, colormaps, the phantom's arithmetic -- goes between
`# sphinx_gallery_start_ignore` and `# sphinx_gallery_end_ignore`, which keeps
it off the page and in the downloadable script and notebook. Anything a reader
would type themselves stays visible.  Literature is cited with numbered
footnotes and listed in a *References* section at the bottom of the page.

An explanation page with more than one `##` section opens with a TL;DR admonition
(```` ```{admonition} TL;DR ```` with `:class: tldr`) directly under its title,
stating only what the page establishes; a page with a single section may omit
it, landing pages, API pages and examples have none, and `tests/test_docs.py`
holds it.  Every example page carries an *Open in Colab*
badge under its title, inserted at build time by `docs/colab.py`, which also
writes a copy of each gallery notebook into the built site under `_colab/`
with a note and a `%pip install` cell in front; the notebook the page offers
for download is left as sphinx-gallery writes it.

`./scripts/build_docs.sh` renders the example pages without running them, which
needs no compiled library; `--execute` runs them, which needs one and the
packages `docs/examples/index.md` names. The docs workflow does both, and
publishes the executed build into the `gh-pages` branch, which Pages serves:
one directory per version, `latest` from `main` and `vX.Y.Z` and `stable`
from a release tag, with the version switcher reading `versions.json` beside
them.  Links from the README into the site name a version directory.
`./scripts/build_docs_pdf.sh` renders the same
sources as one PDF, which the release workflow attaches to a release as
`bartorch-docs.pdf`.  `scripts/make_artwork.py` draws the logo, the mark and
the explanation figures under `docs/_static/`.

