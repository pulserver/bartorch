"""The centring of the Fourier transform, taken out of the transform.

BART's centred transform is a modulation, its plain transform and the same
modulation again.  The modulations are diagonal, so they can go anywhere a
diagonal goes: :func:`bartorch.fft` puts them in the passes either side of an
out-of-place transform instead of copying its input first, and the Cartesian
SENSE operator puts the image-side one on the image once and the k-space-side
one into the pattern, so that every slab of coils runs BART's plain transform.

Neither changes what is computed, so the tests hold both against BART's own
command and chain of operators and against torch's transform written out, on
even sizes, where the fold is taken, and odd ones, where it is not.
"""

import pytest
import torch

import bartorch
from bartorch import _abi, linop
from bartorch._dispatch import dispatch
from bartorch._lib import library
from bartorch._operator import axes_flags

requires_cuda = pytest.mark.skipif(
    not bartorch._cuda.available(), reason="no CUDA device, or the library was built without CUDA"
)
DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]

# float32 round-off over transforms of a few hundred points, relative to the
# largest value: the fold reorders a product of unit-modulus factors and so
# moves the last bit, and nothing more.
TOL = 2e-6


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.cpu(), want.cpu()
    assert got.shape == want.shape, (got.shape, want.shape)
    return float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))


def _fftc(x: torch.Tensor, axes, inverse=False) -> torch.Tensor:
    """The centred unitary transform, written with torch's."""
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    return torch.fft.fftshift(f(torch.fft.ifftshift(x, dim=axes), dim=axes, norm="ortho"), dim=axes)


# --- bartorch.fft -------------------------------------------------------------

# Even axes multiples of four, of two only, odd axes, a single axis, and an
# axis past the first three, which the modulation kernel does not cover.
FFT_CASES = [
    ((3, 8, 12, 16), (-3, -2, -1)),
    ((2, 6, 10), (-2, -1)),
    ((2, 5, 7, 9), (-3, -2, -1)),
    ((5, 7, 12), (-1,)),
    ((6, 4, 8, 8), (0, -1)),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,axes", FFT_CASES)
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("unitary", [False, True])
@pytest.mark.parametrize("uncentred", [False, True])
def test_the_fft_is_the_command_to_round_off(device, shape, axes, inverse, unitary, uncentred):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.complex64, device=device)
    got = bartorch.fft(x, axes, inverse=inverse, unitary=unitary, uncentred=uncentred)
    want = dispatch(
        "fft",
        [x],
        None,
        _pos=[axes_flags(axes, x.ndim)],
        i=inverse,
        u=unitary,
        n=uncentred,
    )
    assert got.device == x.device
    assert _rel(got, want) < TOL


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,axes", FFT_CASES)
def test_the_centred_fft_is_torchs_shifted_transform(device, shape, axes):
    torch.manual_seed(1)
    x = torch.randn(*shape, dtype=torch.complex64, device=device)
    assert _rel(bartorch.fft(x, axes, unitary=True), _fftc(x, axes)) < TOL
    assert _rel(bartorch.ifft(x, axes, unitary=True), _fftc(x, axes, inverse=True)) < TOL


@pytest.mark.parametrize("device", DEVICES)
def test_the_fft_leaves_its_input_untouched(device):
    """The input is no longer copied before the transform, so it must not be written."""
    torch.manual_seed(2)
    x = torch.randn(4, 8, 12, dtype=torch.complex64, device=device)
    before = x.clone()
    for uncentred in (False, True):
        bartorch.fft(x, (-2, -1), uncentred=uncentred)
    assert torch.equal(x, before)


def test_the_fft_answers_the_numbers_of_the_command_in_the_shape_of_its_input():
    x = torch.randn(1, 1, 8, 6, dtype=torch.complex64)
    want = dispatch("fft", [x], None, _pos=[axes_flags((-2, -1), x.ndim)])
    got = bartorch.fft(x, (-2, -1))
    assert got.shape == x.shape
    assert torch.equal(got.reshape(want.shape), want)


# --- the Cartesian SENSE operator ---------------------------------------------


def _maps(coils, spatial, seed):
    torch.manual_seed(seed)
    maps = torch.randn(coils, *spatial, dtype=torch.complex64)
    return maps / maps.abs().pow(2).sum(0, keepdim=True).sqrt()


def _mask(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=g) < 0.6).to(torch.complex64)


def _dense(maps, pattern, basis, ndim):
    """A, A^H and A^H A written out with torch's transform."""
    axes = tuple(range(-ndim, 0))

    def forward(x):
        if basis is None:
            return pattern * _fftc(maps * x, axes)
        k = _fftc(maps[:, None] * x[None], axes)  # (coils, coeffs, ...)
        return pattern * torch.einsum("ca...,at->ct...", k, basis.to(k.dtype))

    def adjoint(y):
        y = pattern.conj() * y
        if basis is not None:
            y = torch.einsum("ct...,at->ca...", y, basis.to(y.dtype).conj())
            return (maps[:, None].conj() * _fftc(y, axes, inverse=True)).sum(0)
        return (maps.conj() * _fftc(y, axes, inverse=True)).sum(0)

    return forward, adjoint


# (sensitivities, image, pattern, basis or None, the centring taken)
SENSE_CASES = {
    "3d even": ((4, 6, 8, 10), (6, 8, 10), (6, 8, 1), None, "folded"),
    "3d full pattern": ((3, 4, 12, 8), (4, 12, 8), (4, 12, 8), None, "folded"),
    "2d axes of two mod four": ((4, 6, 10), (6, 10), (6, 1), None, "folded"),
    "3d odd": ((3, 5, 7, 9), (5, 7, 9), (5, 7, 9), None, "transform"),
    "2d one odd axis": ((4, 7, 10), (7, 10), (7, 1), None, "transform"),
    "2d basis": ((4, 8, 10), (3, 8, 10), (5, 8, 1), (3, 5), "folded"),
}


def _sense_case(name, device):
    mshape, ishape, pshape, bshape, centring = SENSE_CASES[name]
    ndim = len(mshape) - 1
    maps = _maps(mshape[0], mshape[1:], seed=3).to(device)
    pattern = _mask(pshape, seed=4).to(device)
    basis = None
    if bshape is not None:
        torch.manual_seed(5)
        basis = torch.linalg.qr(torch.randn(bshape[1], bshape[0], dtype=torch.complex64))[0].T
        basis = basis.contiguous().to(device)
    torch.manual_seed(6)
    x = torch.randn(ishape, dtype=torch.complex64, device=device)
    return maps, pattern, basis, x, ndim, centring


def _operator(maps, ishape, pattern, basis, coil_batch):
    return linop.CartesianSense(maps, ishape, pattern, basis=basis, coil_batch=coil_batch)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(SENSE_CASES))
def test_the_folded_encoding_is_the_centred_one(device, name):
    maps, pattern, basis, x, ndim, centring = _sense_case(name, device)
    lib = library()
    folds = lib.bartorch_encoding_counter(_abi.BARTORCH_ENCODING_UNCENTRED)

    A = _operator(maps, tuple(x.shape), pattern, basis, coil_batch=2)
    forward, adjoint = _dense(maps, pattern, basis, ndim)

    assert A.plan.executor == "slab" and A.plan.centring == centring
    taken = lib.bartorch_encoding_counter(_abi.BARTORCH_ENCODING_UNCENTRED) - folds
    assert taken == (1 if centring == "folded" else 0)

    y = A(x)
    torch.manual_seed(7)
    k = torch.randn(y.shape, dtype=torch.complex64, device=device)

    # BART's chain over every coil at once lays the samples out with the coils
    # before the frames, so a basis has no chain to be held against.
    if basis is None:
        chain = _operator(maps, tuple(x.shape), pattern, basis, coil_batch=0)
        assert chain.plan.executor == "chain" and chain.plan.centring == "transform"
        assert _rel(y, chain(x)) < TOL
        assert _rel(A.H(k), chain.H(k)) < TOL

    assert _rel(y, forward(x)) < TOL
    assert _rel(A.H(k), adjoint(k)) < TOL
    assert _rel(A.normal(x), adjoint(forward(x))) < TOL
    assert _rel(A.H(A(x)), adjoint(forward(x))) < TOL


@requires_cuda
@pytest.mark.parametrize("name", ["3d even", "2d basis"])
def test_a_folded_operator_on_the_card_takes_host_operands(name):
    """Host samples are copied a slab at a time rather than read where they lie."""
    maps, pattern, basis, x, _, _ = _sense_case(name, "cuda")
    A = _operator(maps, tuple(x.shape), pattern, basis, coil_batch=2)
    assert A.plan.centring == "folded"

    y = A(x)
    assert _rel(A(x.cpu()), y) < TOL
    assert _rel(A.H(y.cpu()), A.H(y)) < TOL


@pytest.mark.parametrize("device", DEVICES)
def test_a_folded_operator_with_sets_and_a_batch_is_the_centred_one(device):
    """Sets are contracted by the sensitivities, and a batch puts axes above the coils."""
    torch.manual_seed(8)
    batch, sets, coils, ny, nx = 2, 2, 4, 8, 12
    maps = torch.randn(batch, sets, coils, ny, nx, dtype=torch.complex64, device=device)
    pattern = _mask((ny, 1), seed=9).to(device)
    x = torch.randn(batch, sets, ny, nx, dtype=torch.complex64, device=device)

    A = linop.CartesianSense(maps, tuple(x.shape), pattern, coil_batch=2)
    assert A.plan.centring == "folded"

    y = A(x)
    for b in range(batch):
        want = pattern * _fftc((maps[b] * x[b][:, None]).sum(0), (-2, -1))
        assert _rel(y[b], want) < TOL

    torch.manual_seed(10)
    k = torch.randn(y.shape, dtype=torch.complex64, device=device)
    want = torch.stack(
        [
            (maps[b].conj() * _fftc(pattern.conj() * k[b], (-2, -1), inverse=True)[None]).sum(1)
            for b in range(batch)
        ]
    )
    assert _rel(A.H(k), want) < TOL
