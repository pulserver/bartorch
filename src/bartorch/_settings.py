"""Process-wide settings, build information and CUDA controls, exported by :mod:`bartorch`."""

from __future__ import annotations

from bartorch import _cuda
from bartorch._dispatch import (
    get_debug_level,
    set_debug_level,
    set_num_threads,
)

__all__ = [
    "bart_version",
    "cuda_available",
    "empty_cuda_memcache",
    "get_debug_level",
    "set_cuda_streams",
    "set_debug_level",
    "set_num_threads",
    "show_config",
    "use_cuda_memcache",
]


def bart_version() -> str:
    """Version string of the embedded BART.

    Returns
    -------
    str
        BART's version, such as ``v1.0.00``.

    Examples
    --------
    >>> import bartorch
    >>> bartorch.bart_version().startswith("v")
    True
    """
    from bartorch._lib import library

    return library().bartorch_bart_version().decode()


def show_config(mode: str = "stdout") -> dict[str, dict[str, str]] | None:
    """How the library was built, and the library serving each BLAS, LAPACK and FFT routine.

    ``build`` holds the BART version, the compiler, the nested-function mode,
    the OpenMP, CUDA and FINUFFT configuration and the width of ``long``;
    ``routines`` holds, per BLAS and LAPACK routine and for ``fft`` (BART's
    transform) and ``finufft_fft`` (FINUFFT's), the library that serves it,
    as resolved when the first command ran.

    Parameters
    ----------
    mode : {"stdout", "dicts"}, default="stdout"
        Print the two tables, or return them.

    Returns
    -------
    dict or None
        ``{"build": {...}, "routines": {...}}`` for ``"dicts"``; ``None`` after
        printing.

    Raises
    ------
    ValueError
        If ``mode`` is neither.

    Examples
    --------
    >>> import bartorch
    >>> config = bartorch.show_config(mode="dicts")
    >>> config["build"]["bart"].startswith("v")
    True
    >>> "fft" in config["routines"]
    True
    """
    from bartorch import _backend
    from bartorch._dispatch import _ensure_ready
    from bartorch._lib import library

    if mode not in ("stdout", "dicts"):
        raise ValueError(f"mode is 'stdout' or 'dicts', not {mode!r}")
    _ensure_ready()
    text = library().bartorch_build_info().decode()
    build = dict(entry.partition("=")[::2] for entry in text.split(",") if entry)
    config = {"build": build, "routines": _backend.sources()}
    if mode == "dicts":
        return config
    for section, table in config.items():
        print(f"{section}:")
        for name, value in table.items():
            print(f"  {name:<18}{value}")
    return None


def cuda_available() -> bool:
    """Whether BART can run on a CUDA device: built with CUDA, and a device present.

    Returns
    -------
    bool
        True when the library has BART's CUDA kernels and torch sees a device.

    Examples
    --------
    >>> import bartorch
    >>> isinstance(bartorch.cuda_available(), bool)
    True
    """
    return _cuda.available()


def set_cuda_streams(n: int) -> None:
    """Set the number of CUDA streams BART runs on.

    More than one lets BART overlap its transfers with its arithmetic.

    Parameters
    ----------
    n : int
        Stream count, 1 to 8.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If BART refuses ``n``.

    Examples
    --------
    >>> import bartorch
    >>> if bartorch.cuda_available():
    ...     bartorch.set_cuda_streams(2)
    """
    _cuda.set_streams(n)


def empty_cuda_memcache() -> None:
    """Hand the device memory BART's cache holds back to the driver.

    The cache keeps what an operator freed for its next application, which
    makes an iterative solve's allocations cheap; between stages that run
    elsewhere -- a solve, then a network -- it holds memory nothing uses.
    Clearing it there frees that memory without slowing the solve.  A no-op
    without CUDA.

    Returns
    -------
    None

    Examples
    --------
    >>> import bartorch
    >>> bartorch.empty_cuda_memcache()
    """
    from bartorch._lib import library

    library().bartorch_cuda_memcache_clear_all()


def use_cuda_memcache(enable: bool) -> None:
    """Set whether BART keeps freed device memory for its own reuse.

    Off, memory goes back to the driver as soon as BART is done with it, where
    torch's allocator can take it, at the cost of slower allocation.  A BART
    command clears the cache when it ends; the setting matters for operators.

    Parameters
    ----------
    enable : bool
        Keep freed memory in BART's cache.

    Returns
    -------
    None

    Examples
    --------
    >>> import bartorch
    >>> bartorch.use_cuda_memcache(False)
    >>> bartorch.use_cuda_memcache(True)
    """
    _cuda.use_memcache(enable)
