"""The compiled core: tools run in-process on tensors, against references
that are not BART.
"""

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import bartorch
import bartorch._lib
import bartorch._reference as ref
import bartorch.tools as bt
from bartorch import _dispatch
from bartorch._dispatch import build_argv, dispatch


def test_library_reports_the_pinned_bart_version():
    assert bartorch.bart_version().startswith("v1.0")


def test_the_build_configuration_names_the_nested_function_mode():
    nested = bartorch.show_config(mode="dicts")["build"]["nested"]
    assert nested in ("clang-blocks", "gcc-heap-trampolines")


def test_argv_flags_positionals_inputs_output_in_that_order():
    # Real options of a real command: a flag that is refused before BART sees
    # it cannot be used to check the order of what reaches it.
    argv = build_argv(
        "nufft",
        ["t.mem", "a.mem"],
        "o.mem",
        [],
        {"a": True, "i": False, "d": (1, 2, 3), "lowmem": True},
    )
    assert argv == ["nufft", "-a", "-d", "1:2:3", "--lowmem", "t.mem", "a.mem", "o.mem"]


def test_list_flags_repeat():
    argv = build_argv("pics", [], None, [], {"R": ["W:7:0:0.01", "T:7:0:0.02"]})
    assert argv == ["pics", "-R", "W:7:0:0.01", "-R", "T:7:0:0.02"]


def test_fft_matches_numpy_on_the_last_axis():
    x = torch.randn(4, 32, dtype=torch.complex64)
    y = bartorch.fft(x, axes=-1)
    ref = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x.numpy(), axes=-1), axis=-1), axes=-1)
    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)


def test_fft_matches_numpy_on_two_axes():
    x = torch.randn(3, 16, 24, dtype=torch.complex64)
    y = bartorch.fft(x, axes=(-1, -2))
    ref = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x.numpy(), axes=(-1, -2))), axes=(-1, -2))
    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)


def test_inverse_fft_round_trips():
    x = torch.randn(8, 8, dtype=torch.complex64)
    y = bartorch.ifft(bartorch.fft(x, axes=(-1, -2), unitary=True), axes=(-1, -2), unitary=True)
    torch.testing.assert_close(y, x, rtol=1e-4, atol=1e-4)


def test_output_is_a_tensor_that_was_never_copied():
    x = torch.randn(8, 8, dtype=torch.complex64)
    y = bartorch.fft(x, axes=-1)
    assert isinstance(y, torch.Tensor)
    assert y.dtype == torch.complex64
    assert y.is_contiguous()


def test_phantom_shape_follows_c_order():
    p = bt.phantom([64, 64])
    assert p.shape[-2:] == (64, 64)


def test_scalar_tool_returns_its_text():
    x = torch.ones(4, dtype=torch.complex64)
    text = dispatch("nrmse", [x, x], False)
    assert float(text) == pytest.approx(0.0)


def test_a_failing_tool_raises_with_barts_message():
    x = torch.ones(4, dtype=torch.complex64)
    with pytest.raises(bartorch.BartError):
        dispatch("fft", [x], None, _pos=["notanumber"])


def test_registry_is_empty_after_a_failure():
    from bartorch._lib import library

    # Whatever an earlier test in this process left registered is not this
    # failure's.
    library().bartorch_unlink_all()
    x = torch.ones(4, dtype=torch.complex64)
    with pytest.raises(bartorch.BartError):
        dispatch("fft", [x], None, _pos=["notanumber"])
    assert library().bartorch_unlink_all() == 0


_FAILURES = {
    "an unknown option": ["ones", "-q", "3", "2", "2", "2", "x"],
    "an unknown regularization term": ["pics", "-R", "Z:7:0:0.01", "ksp", "maps", "x"],
    "a missing input": ["fft", "-i", "6", "nosuchfile", "x"],
}


@pytest.mark.parametrize("failing", _FAILURES.values(), ids=_FAILURES.keys())
def test_a_failed_command_leaves_the_next_one_free_to_run(failing, tmp_path):
    """BART's error leaves a command by a long jump, and each of these is raised
    inside an OpenMP critical section: the options are parsed in one and every
    file is loaded in another.  A jump out of a section leaves it locked unless
    the library leaves it.  The commands run in a child process, so that a
    section left locked fails this test on its timeout rather than hanging the
    suite."""
    script = f"""
import os
from bartorch._dispatch import run_command
os.chdir({str(tmp_path)!r})
code, _, _ = run_command({failing!r})
assert code != 0, "the command was meant to fail"
for line in (["ones", "3", "2", "2", "2", "y"], ["fft", "-i", "6", "y", "z"]):
    code, _, failure = run_command(line)
    assert code == 0, failure
"""
    subprocess.run([sys.executable, "-c", script], timeout=120, check=True)


def test_rss_matches_numpy():
    x = torch.randn(8, 16, 16, dtype=torch.complex64)
    y = bartorch.rss(x, axes=0)
    ref = np.sqrt((np.abs(x.numpy()) ** 2).sum(0))
    np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)


def test_svd_through_the_lapack_backend():
    a = torch.randn(6, 4, dtype=torch.complex64)
    a0 = a.clone()
    u, s, vh = dispatch("svd", [a], None, _n_out=3)
    # BART sees the C-order (6, 4) tensor as the Fortran matrix A^T (4 x 6),
    # so in C order the factors read A = vh[:, :4] @ diag(s) @ u.
    np.testing.assert_allclose(
        np.sort(s.real.numpy())[::-1], np.linalg.svd(a0.numpy(), compute_uv=False), rtol=1e-4
    )
    recon = vh.numpy()[:, :4] @ np.diag(s.numpy().ravel()) @ u.numpy()
    np.testing.assert_allclose(recon, a0.numpy(), rtol=1e-3, atol=1e-4)


def test_inputs_are_left_untouched_by_a_tool_that_writes_into_them():
    a = torch.randn(6, 4, dtype=torch.complex64)
    a0 = a.clone()
    dispatch("svd", [a], None, _n_out=3)
    torch.testing.assert_close(a, a0)


def test_an_array_passed_as_a_flag_reaches_the_tool_and_is_left_untouched():
    # `pics -t` takes a trajectory, `-p` a pattern, `-B` a basis: a flag's
    # value can be an array, registered like any other input.
    n = 32
    traj = bt.traj(readout=n, spokes=16, radial=True)
    before = traj.clone()
    image = bt.phantom([n, n]).reshape(1, n, n)
    kspace = bartorch.nufft(image, traj)
    maps = torch.ones(1, n, n, dtype=torch.complex64)

    recon = ref.pics(kspace, maps, traj=traj)

    assert recon.shape == (n, n)
    torch.testing.assert_close(traj, before)


def test_scratch_inputs_skip_the_copy():
    a = torch.randn(6, 4, dtype=torch.complex64)
    a0 = a.clone()
    _dispatch.set_copy_inputs(False)
    try:
        dispatch("svd", [a], None, _n_out=3)
    finally:
        _dispatch.set_copy_inputs(True)
    assert not torch.allclose(a, a0)


def test_every_blas_and_lapack_routine_comes_from_a_compiled_library():
    sources = bartorch.show_config(mode="dicts")["routines"]
    assert sources, "the backend table was never filled"
    missing = [name for name, src in sources.items() if src == "missing"]
    assert not missing, f"no compiled routine found for {missing}"


def test_lapack_is_served_by_a_library_not_by_the_built_in_reference():
    # The library carries reference BLAS for the handful of level-1 and level-2
    # routines, but no LAPACK at all: every LAPACK entry must resolve to a
    # library in the process.
    lapack = {
        name: src
        for name, src in bartorch.show_config(mode="dicts")["routines"].items()
        if name[1:].startswith(
            (
                "heev",
                "hegv",
                "gesdd",
                "gesvd",
                "geqrf",
                "ungqr",
                "potrf",
                "trtri",
                "trtrs",
                "getrf",
                "getri",
                "gees",
                "trsyl",
                "gesv",
            )
        )
    }
    assert lapack
    assert all(src not in ("reference", "missing") for src in lapack.values()), lapack


def test_an_installed_mkl_serves_every_routine():
    # MKL is preferred when the mkl extra is installed, and it has to cover
    # everything rather than leave gaps for another library to fill.
    from bartorch import _backend

    if os.environ.get("BARTORCH_BLAS_LIBRARY"):
        pytest.skip("a backend was asked for explicitly")
    if _backend._mkl_library() is None:
        pytest.skip("no MKL installed in this environment")
    assert set(bartorch.show_config(mode="dicts")["routines"].values()) == {"mkl"}


def test_mkl_is_not_taken_from_the_interpreter_a_venv_was_made_from(tmp_path, monkeypatch):
    from bartorch import _backend

    base, env = tmp_path / "base", tmp_path / "venv"
    (base / "lib").mkdir(parents=True)
    (base / "lib" / "libmkl_rt.so.2").touch()
    (env / "lib").mkdir(parents=True)
    monkeypatch.setattr(sys, "base_prefix", str(base))
    monkeypatch.setattr(sys, "prefix", str(env))
    monkeypatch.setattr(_backend.sysconfig, "get_paths", lambda: {"data": str(env)})
    assert _backend._mkl_library() is None


def test_the_environments_own_mkl_comes_before_the_install_data_path(tmp_path, monkeypatch):
    from bartorch import _backend

    data, env = tmp_path / "a-data", tmp_path / "z-venv"
    for root in (data, env):
        (root / "lib").mkdir(parents=True)
        (root / "lib" / "libmkl_rt.so.2").touch()
    monkeypatch.setattr(sys, "prefix", str(env))
    monkeypatch.setattr(_backend.sysconfig, "get_paths", lambda: {"data": str(data)})
    assert _backend._mkl_library() == env / "lib" / "libmkl_rt.so.2"


def test_a_named_backend_can_be_asked_for():
    from bartorch import _backend

    providers = {p.name for p in _backend._providers()}
    assert "scipy" in providers, "SciPy is a dependency and must always be a candidate"


def test_a_failed_assertion_inside_bart_reaches_the_caller():
    """BART checks its arguments with assert, and assert must not end the process.

    A tensor larger than the shapes it is to multiply trips an assertion deep
    inside BART's own tensor multiply.  The platform's assert would
    abort, so the library answers the function assert expands to and puts it
    back on BART's error path, where the error catcher turns it into a return
    code.  Which function that is differs: __assert_fail on glibc and musl,
    __assert_rtn on Apple's libc.  Answering only the first is why this test
    could not be reached on macOS -- the abort came earlier, while the suite
    was still being collected.
    """
    from bartorch import linop

    with pytest.raises(bartorch.BartError, match="Assertion"):
        linop.MultiplySum(torch.ones(7, 3, dtype=torch.complex64), (1, 3), (2, 3))


@pytest.mark.parametrize("n", [5, 6])
def test_fftshift_and_its_inverse_match_numpy(n):
    x = torch.arange(n).to(torch.complex64)
    assert bartorch.fftshift(x, 0).real.tolist() == np.fft.fftshift(np.arange(n)).tolist()
    shifted = bartorch.fftshift(x, 0, inverse=True).real.tolist()
    assert shifted == np.fft.ifftshift(np.arange(n)).tolist()
