"""The solvers as functions, and a denoiser standing where a term goes.

Two claims.  That `optim.fista(y, A, term, ...)` is `FISTA(term,
...)(y, A)` and nothing else.  And that a denoiser in
:class:`~bartorch.priors.ImplicitPrior` goes wherever a term goes, which makes
a plug-and-play reconstruction BART's iteration with the threshold replaced.
"""

import pytest
import torch

from bartorch import linop, optim, priors
from bartorch.optim._linear import ADMM, CG, FISTA, IST, PRIDU
from bartorch.priors._terms import WaveletNIHT

SHAPE = (1, 8, 8)


def _rand(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


@pytest.fixture
def problem():
    torch.manual_seed(0)
    A = linop.FFT(SHAPE, axes=(-1, -2))
    return A, A(_rand(*SHAPE))


# --- the same thing said in one expression ------------------------------------


@pytest.mark.parametrize(
    "call,build",
    [
        (
            lambda y, A, t: optim.ist(y, A, t, maxiter=8, step=0.7),
            lambda t: IST(t, maxiter=8, step=0.7),
        ),
        (
            lambda y, A, t: optim.fista(y, A, t, maxiter=8, step=0.7),
            lambda t: FISTA(t, maxiter=8, step=0.7),
        ),
        (
            lambda y, A, t: optim.admm(y, A, t, maxiter=8, cg_maxiter=4),
            lambda t: ADMM(t, maxiter=8, cg_maxiter=4),
        ),
        (
            lambda y, A, t: optim.pridu(y, A, t, maxiter=8, step=0.95),
            lambda t: PRIDU(t, maxiter=8, step=0.95),
        ),
    ],
    ids=["ist", "fista", "admm", "pridu"],
)
def test_the_function_is_the_class_configured_and_called(call, build, problem):
    A, y = problem
    term = priors.L1(0.05)
    assert torch.equal(call(y, A, term), build(term)(y, A))


def test_conjugate_gradients_too(problem):
    A, y = problem
    assert torch.equal(optim.cg(y, A, 0.1, maxiter=8), CG(0.1, maxiter=8)(y, A))


def test_a_warm_start_goes_through(problem):
    A, y = problem
    term = priors.L1(0.05)
    x0 = _rand(*SHAPE)
    assert torch.equal(
        optim.fista(y, A, term, maxiter=8, step=0.7, x0=x0),
        FISTA(term, maxiter=8, step=0.7)(y, A, x0),
    )
    assert not torch.equal(
        optim.fista(y, A, term, maxiter=8, step=0.7, x0=x0),
        optim.fista(y, A, term, maxiter=8, step=0.7),
    )


def test_several_terms_are_taken_as_a_list(problem):
    A, y = problem
    terms = [priors.L1(0.05), priors.TotalVariation((-1, -2), 0.01)]
    assert torch.equal(
        optim.admm(y, A, terms, maxiter=8, cg_maxiter=4),
        ADMM(terms, maxiter=8, cg_maxiter=4)(y, A),
    )


# --- a denoiser where a term goes ---------------------------------------------


def _denoiser(kernel_size: int = 3):
    models = pytest.importorskip("deepinv.models")
    MedianFilter, to_complex_denoiser = models.MedianFilter, models.to_complex_denoiser

    # An image here is complex and most denoisers are not; `median_out` is not
    # implemented for complex tensors at all, so this is the wrapper's job.
    return priors.ImplicitPrior(
        to_complex_denoiser(MedianFilter(kernel_size=kernel_size)), sigma=0.05
    )


@pytest.mark.parametrize(
    "solve",
    [
        lambda y, A, p: optim.fista(y, A, p, maxiter=6, step=0.7),
        lambda y, A, p: optim.ist(y, A, p, maxiter=6, step=0.7),
        lambda y, A, p: optim.admm(y, A, p, maxiter=6, cg_maxiter=3),
        lambda y, A, p: optim.pridu(y, A, p, maxiter=6, step=0.95),
    ],
    ids=["fista", "ist", "admm", "pridu"],
)
def test_a_denoiser_stands_where_a_term_would(solve, problem):
    A, y = problem
    got = solve(y, A, _denoiser())
    assert got.shape == A.ishape
    assert torch.isfinite(got.abs()).all()
    assert not torch.equal(got, torch.zeros_like(got))


def test_a_denoiser_and_a_term_split_apart_in_the_same_solve(problem):
    """Which is what the alternating-direction solver is for: each term gets
    its own split variable, whoever wrote it."""
    A, y = problem
    got = optim.admm(
        y,
        A,
        [_denoiser(), priors.TotalVariation((-1, -2), 0.01)],
        maxiter=6,
        cg_maxiter=3,
    )
    assert got.shape == A.ishape
    assert torch.isfinite(got.abs()).all()


def test_the_denoiser_is_what_changes_the_answer(problem):
    """A median filter takes no noise level, so it is its window that says how
    much it smooths.  Which is the point: the prior is whatever was handed
    over, and the iteration does not look inside it."""
    A, y = problem
    wide = optim.fista(y, A, _denoiser(7), maxiter=6, step=0.7)
    narrow = optim.fista(y, A, _denoiser(3), maxiter=6, step=0.7)
    assert not torch.equal(wide, narrow)


# --- and what it cannot be ----------------------------------------------------


def test_there_is_no_library_route_for_a_denoiser(problem):
    """BART has no way to be handed one, and the refusal says so."""
    A, y = problem
    solver = FISTA(_denoiser(), maxiter=6, step=0.7)
    with pytest.raises(ValueError, match="no library route"):
        solver._in_library(y, A)


def test_something_that_is_neither_is_still_refused(problem):
    A, y = problem
    with pytest.raises(TypeError, match="a term from bartorch.priors"):
        optim.fista(y, A, object(), maxiter=6)
    with pytest.raises(TypeError, match="ImplicitPrior"):
        optim.fista(y, A, lambda x: x, maxiter=6)


# --- and what runs underneath it ----------------------------------------------


@pytest.mark.parametrize(
    "call,block",
    [
        (lambda y, A, t: optim.ist(y, A, t, maxiter=4, step=0.7), "ISTBlock"),
        (lambda y, A, t: optim.fista(y, A, t, maxiter=4, step=0.7), "FISTABlock"),
        (lambda y, A, t: optim.admm(y, A, t, maxiter=2, cg_maxiter=4), "ADMMBlock"),
        (lambda y, A, t: optim.pridu(y, A, t, maxiter=4, step=0.95), "PRIDUBlock"),
    ],
    ids=["ist", "fista", "admm", "pridu"],
)
def test_the_function_runs_the_block_and_not_a_second_implementation(
    problem, monkeypatch, call, block
):
    """function -> solver -> the block: there is exactly one copy of each step,
    and it is the copy the suite holds against the library."""
    cls = getattr(optim, block)
    seen = []
    original = cls.forward
    monkeypatch.setattr(
        cls, "forward", lambda self, *a, **kw: seen.append(1) or original(self, *a, **kw)
    )

    A, y = problem
    call(y, A, priors.L1(0.01))
    assert seen, f"{block} was never stepped, so something else ran the iteration"


# --- the function layer covers every solver ---------------------------------


def test_a_solver_is_a_function_and_not_a_class():
    """The function is the one call path; a solver class is not public."""
    classes = {n for n in optim.__all__ if n[0].isupper() and not n.endswith("Block")}
    assert classes == {"Tikhonov", "FixedPoint"}
    assert {"admm", "cg", "fista", "ist", "pocs", "pridu"} <= set(optim.__all__)


def test_cg_normal_solves_the_normal_equations_from_a_right_hand_side():
    torch.manual_seed(0)
    A = linop.FFT((8, 8), axes=(-1, -2))
    x = torch.randn(8, 8, dtype=torch.complex64)
    solved = optim.cg_normal(A.H(A(x)) + 0.5 * x, A, 0.5, maxiter=30)
    torch.testing.assert_close(solved, x, rtol=1e-3, atol=1e-4)
