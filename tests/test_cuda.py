"""The CUDA surface.

Most of this runs without a device: the API has to report honestly that there
is none and refuse device tensors with a message that says what to do.  The
tests that need a card skip when there is none.
"""

import pytest
import torch

import bartorch
import bartorch._reference as ref
import bartorch.tools as bt
from bartorch import linop
from bartorch._operator import check_device
from bartorch.tools import _calib

requires_cuda = pytest.mark.skipif(
    not bartorch._cuda.available(), reason="no CUDA device, or the library was built without CUDA"
)


def test_the_cuda_surface_agrees_with_how_the_library_was_built():
    assert bartorch._cuda.built() == ("ON" == bartorch.show_config(mode="dicts")["build"]["cuda"])


def test_device_count_is_zero_when_the_library_has_no_cuda():
    if not bartorch._cuda.built():
        assert bartorch._cuda.device_count() == 0
        assert not bartorch._cuda.available()


def test_free_memory_reports_minus_one_without_a_device():
    if not bartorch._cuda.available():
        assert bartorch._cuda.free_memory() == -1


def test_emptying_barts_device_cache_is_safe_with_or_without_a_device():
    bartorch.empty_cuda_memcache()  # a no-op without CUDA, a release with it
    bartorch.empty_cuda_memcache()


def test_a_device_tensor_is_refused_with_a_message_naming_the_remedy():
    if bartorch._cuda.available() or not torch.cuda.is_available():
        pytest.skip("a device is usable here, so the refusal does not apply")
    x = torch.randn(4, 8, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="cpu"):
        bartorch.fft(x, axes=-1)


def test_stream_count_is_rejected_outside_barts_range():
    if not bartorch._cuda.built():
        pytest.skip("no CUDA in this build")
    with pytest.raises(ValueError):
        bartorch._cuda.set_streams(0)
    with pytest.raises(ValueError):
        bartorch._cuda.set_streams(99)


def test_a_command_given_inputs_on_two_devices_is_refused_before_bart_sees_them():
    kspace = bt.phantom(32, coils=4, kspace=True)
    matrix = _calib.cc(kspace, channels=2, matrix=True)
    with pytest.raises(ValueError, match="same device"):
        _calib.ccapply(kspace, matrix.to("meta"), channels=2)


@requires_cuda
def test_a_tool_on_a_device_tensor_returns_a_device_tensor():
    x = torch.randn(4, 32, dtype=torch.complex64, device="cuda")
    y = bartorch.fft(x, axes=-1)
    assert y.device.type == "cuda"
    assert y.device.index == x.device.index


@requires_cuda
def test_a_tool_gives_the_same_answer_on_the_device_as_on_the_host():
    x = torch.randn(4, 32, dtype=torch.complex64)
    host = bartorch.fft(x, axes=-1)
    device = bartorch.fft(x.cuda(), axes=-1)
    torch.testing.assert_close(device.cpu(), host, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_an_operator_applies_on_the_device():
    n = 32
    x = torch.randn(1, n, n, dtype=torch.complex64, device="cuda")
    F = linop.FFT((1, n, n), axes=(-1, -2))
    y = F(x)
    assert y.device.type == "cuda"
    torch.testing.assert_close(y.cpu(), F(x.cpu()), rtol=1e-4, atol=1e-4)


@requires_cuda
def test_more_than_one_stream_can_be_asked_for():
    was = bartorch._cuda.streams()
    bartorch._cuda.set_streams(2)
    try:
        x = torch.randn(4, 32, dtype=torch.complex64, device="cuda")
        torch.testing.assert_close(
            bartorch.fft(x, axes=-1).cpu(), bartorch.fft(x.cpu(), axes=-1), rtol=1e-4, atol=1e-4
        )
    finally:
        bartorch._cuda.set_streams(was)


@requires_cuda
def test_work_is_ordered_against_torchs_stream_without_synchronising():
    # Queue torch work, then BART work, then read back: the result must see
    # the torch work, which it only does if the streams were ordered.
    n = 64
    x = torch.ones(1, n, n, dtype=torch.complex64, device="cuda")
    for _ in range(50):
        x = x * 1.01
    y = bartorch.fft(x, axes=(-1, -2))
    torch.testing.assert_close(y.cpu(), bartorch.fft(x.cpu(), axes=(-1, -2)), rtol=1e-3, atol=1e-3)


@requires_cuda
def test_every_tool_kept_on_the_card_answers_there_and_agrees_with_the_host():
    """The list is a claim about each tool's own code, so it is run, not read.

    BART's ``md_`` operations take the host path unless every argument is on a
    device, and take it silently, so a tool that mixes a host temporary with
    the memory it was handed reads device memory from the host.  Whether one
    does is not something to infer from the source; adding a name to
    ``_ON_DEVICE`` without it passing here is how a segmentation fault gets in.
    """
    from bartorch._dispatch import _ON_DEVICE

    # Enough spokes that `pics` is not solving an ill-posed problem: at a
    # thousandth, conjugate gradients over a heavily undersampled radial set
    # amplify the difference between two libraries into tens of percent, which
    # says nothing about whether the tool ran on the card.
    n, coils, spokes = 32, 2, 64
    torch.manual_seed(0)
    img = bt.phantom([n, n], coils=coils)
    ksp_cart = bartorch.fft(img, axes=(-2, -1))
    traj = bt.traj(readout=n, spokes=spokes, radial=True)
    ksp_rad = bartorch.nufft(img, traj)
    maps = torch.ones(1, coils, 1, n, n, dtype=torch.complex64) / coils**0.5

    # The two sides are FINUFFT and cuFINUFFT, each promised the tolerance
    # the plans were made with, so what they can differ from each other by is
    # about that.  A solve compounds it and is held looser still.
    cases = {
        "fft": (lambda d: bartorch.fft(ksp_cart.to(d), axes=(-2, -1)), 1e-5),
        "ifft": (lambda d: bartorch.ifft(ksp_cart.to(d), axes=(-2, -1)), 1e-5),
        "rss": (lambda d: bartorch.rss(img.to(d), axes=0), 1e-5),
        "nufft": (
            lambda d: bartorch.nufft(img.to(d), traj.to(d)),
            5 * bartorch._finufft.tolerance(),
        ),
        "pics": (lambda d: ref.pics(ksp_rad.to(d), maps.to(d), traj=traj.to(d)), 1e-1),
        "estdims": (lambda d: bt.estdims(traj.to(d)), 0.0),
    }
    assert set(cases) == set(_ON_DEVICE), "every tool kept on the card needs a case here"

    for name, (run, tol) in cases.items():
        on_card, on_host = run("cuda"), run("cpu")
        if not isinstance(on_card, torch.Tensor):
            assert on_card == on_host, name
            continue
        assert on_card.device.type == "cuda", name
        scale = max(float(on_host.abs().max()), 1e-30)
        assert float((on_card.cpu() - on_host).abs().max()) / scale < tol, name


@requires_cuda
def test_a_tool_that_is_not_kept_on_the_card_still_answers_on_it():
    """Crossing to the host is where a tool runs, not what the caller sees."""
    from bartorch._dispatch import _ON_DEVICE

    assert "fftmod" not in _ON_DEVICE
    n, coils = 32, 2
    img = bt.phantom([n, n], coils=coils).cuda()

    out = bartorch.fftmod(img, (-2, -1))
    assert out.device.type == "cuda"
    expected = bartorch.fftmod(img.cpu(), (-2, -1))
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-5)


def _sense_on(device: str, n: int = 16, coils: int = 2) -> linop.CartesianSense:
    sensitivities = torch.ones(coils, n, n, dtype=torch.complex64, device=device)
    pattern = torch.ones(n, n, dtype=torch.complex64, device=device)
    return linop.CartesianSense(sensitivities, (n, n), pattern=pattern)


def test_a_device_operand_for_a_host_operator_is_refused_before_bart_sees_it():
    x = torch.empty(4, dtype=torch.complex64, device="meta")
    with pytest.raises(ValueError, match="built on the host"):
        check_device(torch.device("cpu"), x, "input")


def test_an_operator_holding_no_data_takes_an_operand_anywhere():
    check_device(None, torch.empty(4, dtype=torch.complex64, device="meta"), "input")


@requires_cuda
def test_a_device_operand_for_a_host_operator_raises_instead_of_crashing():
    A = _sense_on("cpu")
    x = torch.randn(A.ishape, dtype=torch.complex64, device="cuda")
    y = torch.randn(A.oshape, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="built on the host"):
        A(x)
    with pytest.raises(ValueError, match="built on the host"):
        A.H(y)
    with pytest.raises(ValueError, match="built on the host"):
        bartorch.optim.cg(y, A, maxiter=2)


@requires_cuda
def test_a_chain_built_on_the_card_takes_host_operands_and_answers_on_the_host():
    A = _sense_on("cuda")
    identity = linop.LinearOperator.from_callbacks(
        A.oshape, A.oshape, lambda k: k.clone(), lambda k: k.clone()
    )
    chain = identity @ A
    x = torch.randn(A.ishape, dtype=torch.complex64)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    forward, back = chain(x), chain.H(y)
    assert forward.device.type == back.device.type == "cpu"
    torch.testing.assert_close(forward, chain(x.cuda()).cpu(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(back, chain.H(y.cuda()).cpu(), rtol=1e-4, atol=1e-4)
    assert bartorch.optim.data_scaling(y, A=chain) == pytest.approx(
        bartorch.optim.data_scaling(y.cuda(), A=chain), rel=1e-5
    )


@requires_cuda
def test_a_starting_image_made_on_the_bare_cuda_device_is_on_the_current_card():
    A = _sense_on("cuda")
    y = torch.randn(A.oshape, dtype=torch.complex64, device=f"cuda:{torch.cuda.current_device()}")
    x0 = torch.zeros(A.ishape, dtype=torch.complex64, device="cuda")
    assert bartorch.optim.cg(y, A, x0=x0, maxiter=2).device == y.device


@requires_cuda
def test_a_starting_image_on_another_device_than_the_data_is_refused():
    A = _sense_on("cuda")
    y = torch.randn(A.oshape, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="x0 is on cpu"):
        bartorch.optim.cg(y, A, x0=torch.zeros(A.ishape, dtype=torch.complex64), maxiter=2)
