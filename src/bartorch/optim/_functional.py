"""The solvers: one function per algorithm, ``optim.fista(y, A, term, maxiter=30)``."""

from __future__ import annotations

import torch

from bartorch.optim._linear import ADMM, CG, FISTA, IST, PRIDU
from bartorch.optim._pocs import POCS

__all__ = ["admm", "cg", "cg_normal", "fista", "ist", "pocs", "pridu"]


def ist(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve a regularized least-squares problem by iterative soft thresholding.

    Minimizes :math:`\tfrac12 \| A x - y \|^2 + g(x)` by alternating a gradient
    step on the data-fidelity term with the proximal operator of ``g``.  Takes
    exactly one regularizer, whose linear transform must be the identity.

    Parameters
    ----------
    y : tensor
        Data of ``A.oshape``.
    A : LinearOperator
        The encoding operator.
    regularizers : Regularizer or ImplicitPrior, default=None
        The single term ``g``.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; without one the iteration starts at zero.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    maxiter : int, default=30
        Number of iterations.
    step : float, default=0.95
        Step size :math:`\tau` of the gradient step.
    eigen : bool, default=False
        Divide the step by :func:`maxeigen` of the normal operator.
    cclambda : float, default=0.0
        Weight of an identity added to the normal operator.
    precond : LinearOperator, default=None
        Left preconditioner :math:`M` from ``A.ishape`` to itself, positive
        definite.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, priors, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> y = A(x)
    >>> xhat = optim.ist(y, A, priors.L1(0.001), maxiter=20)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.0
    """
    return IST(regularizers, **settings)(y, A, x0)


def fista(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve a regularized least-squares problem by fast iterative soft thresholding.

    :func:`ist` with Nesterov momentum between the proximal step and the
    gradient step.  Takes exactly one regularizer, whose linear transform must
    be the identity.

    Parameters
    ----------
    y : tensor
        Data of ``A.oshape``.
    A : LinearOperator
        The encoding operator.
    regularizers : Regularizer or ImplicitPrior, default=None
        The single term ``g`` in
        :math:`\tfrac12 \| A x - y \|^2 + g(x)`.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; without one the iteration starts at zero.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    maxiter : int, default=30
        Number of iterations.
    step : float, default=0.95
        Step size :math:`\tau` of the gradient step.
    eigen : bool, default=False
        Divide the step by :func:`maxeigen` of the normal operator.
    hogwild : bool, default=False
        Halve the step after 10 iterations, and again after each further 20,
        40, ... iterations.
    pqr : tuple of float, default=None
        :math:`(p, q, r)` of the momentum update
        :math:`t_{k+1} = (p + \sqrt{q + r t_k^2}) / 2`; ``None`` is BART's
        ``(1, 1, 4)``.
    cclambda : float, default=0.0
        Weight of an identity added to the normal operator.
    precond : LinearOperator, default=None
        Left preconditioner :math:`M` from ``A.ishape`` to itself, positive
        definite.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, priors, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> y = A(x)
    >>> xhat = optim.fista(y, A, priors.L1(0.001), maxiter=20)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.0
    """
    return FISTA(regularizers, **settings)(y, A, x0)


def admm(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve a regularized least-squares problem by alternating direction multipliers.

    Minimizes :math:`\tfrac12 \| A x - y \|^2 + \sum_j g_j(G_j x - b_j)` by
    splitting each term, so it takes any number of regularizers and, unlike
    :func:`ist` and :func:`fista`, terms whose linear transform :math:`G_j` is
    not the identity -- total variation among them -- and terms with auxiliary
    variables.  Each iteration solves its quadratic subproblem by conjugate
    gradients.

    Parameters
    ----------
    y : tensor
        Data of ``A.oshape``.
    A : LinearOperator
        The encoding operator.
    regularizers : Regularizer or ImplicitPrior, or an iterable of them, default=None
        The terms :math:`g_j`.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; without one the iteration starts at zero.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    maxiter : int, default=30
        Budget of conjugate-gradient iterations over the whole run, not of
        outer iterations; the run stops once the inner iterations spent
        exceed it.
    rho : float, default=0.5
        Penalty parameter :math:`\rho`.
    cg_maxiter : int, default=10
        Conjugate-gradient iterations per x-update.
    cg_maxiter_first : int, default=None
        Conjugate-gradient iterations of the first x-update; ``cg_maxiter``
        when omitted.
    hogwild : bool, default=False
        Double :math:`\rho` after iteration 1, 3, 7, 15, ...  Excludes
        ``dynamic_rho``.
    biases : sequence of tensor, default=None
        The :math:`b_j` in :math:`g_j(G_j x - b_j)`, one per term.
    dynamic_rho : bool, default=False
        Multiply :math:`\rho` by ``tau`` when the primal residual exceeds ``mu``
        times the dual, divide it when the dual exceeds ``mu`` times the primal.
    dynamic_tau : bool, default=False
        Set ``tau`` from the residuals, clipped to ``tau_max`` (residual
        balancing).
    relative_norm : bool, default=False
        Compare the residuals each relative to its scaling.
    fast : bool, default=False
        Skip the residuals, and with them the stopping test.  Excludes
        ``dynamic_rho``.
    alpha : float, default=1.6
        Over-relaxation parameter.
    mu : float, default=3.0
        Residual ratio beyond which ``dynamic_rho`` rescales :math:`\rho`.
    tau_max : float, default=20.0
        Upper bound of ``tau``.
    abstol, reltol : float, default=0.0
        Absolute and relative tolerance of the residual stopping test; with
        both zero only ``maxiter`` ends the run.
    cclambda : float, default=0.0
        Weight of an identity added to the normal operator.
    precond : LinearOperator, default=None
        Left preconditioner :math:`M` from ``A.ishape`` to itself, positive
        definite.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, priors, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> y = A(x)
    >>> xhat = optim.admm(y, A, priors.TotalVariation((-1, -2), 0.001), maxiter=20)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.09
    """
    return ADMM(regularizers, **settings)(y, A, x0)


def pridu(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve a regularized least-squares problem by a primal-dual iteration.

    Minimizes :math:`\tfrac12 \| A x - y \|^2 + \sum_j g_j(G_j x)` by
    Chambolle-Pock, keeping a dual variable per term whose linear transform is
    not the identity and applying the remaining term as a primal proximal step.
    Takes any number of regularizers, terms with a transform, and terms with
    auxiliary variables, and needs no inner solve.

    Parameters
    ----------
    y : tensor
        Data of ``A.oshape``.
    A : LinearOperator
        The encoding operator.
    regularizers : Regularizer or ImplicitPrior, or an iterable of them, default=None
        The terms :math:`g_j`.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; without one the iteration starts at zero.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    maxiter : int, default=30
        Maximum number of iterations.
    step : float, default=0.95
        Product of the dual and primal step sizes, :math:`\sigma \tau`.
    step_ratio : float, default=1.0
        :math:`\sigma / \tau`.
    adaptive_step : bool, default=False
        Adapt :math:`\sigma` and :math:`\tau` at every iteration.
    eigen : bool, default=False
        Divide :math:`\sigma` and :math:`\tau` by the square root of
        :func:`maxeigen` over the encoding and the dual terms.
    hogwild : bool, default=False
        Relax iteration :math:`k` by :math:`0.95^k`.
    cclambda : float, default=0.0
        Weight of an identity added to the normal operator.
    precond : LinearOperator, default=None
        Left preconditioner :math:`M` from ``A.ishape`` to itself, positive
        definite.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, priors, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> y = A(x)
    >>> xhat = optim.pridu(y, A, priors.TotalVariation((-1, -2), 0.001), maxiter=50)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.01
    """
    return PRIDU(regularizers, **settings)(y, A, x0)


def cg(y: torch.Tensor, A, lambda_: float = 0.0, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve a linear least-squares problem by conjugate gradients.

    Minimizes :math:`\| A x - y \|^2 + \lambda \| x \|^2`, and with quadratic
    penalties :math:`\sum_i w_i \| G_i x - b_i \|^2` alongside it.  Takes
    :class:`~bartorch.optim.Tikhonov` penalties through ``terms=``; proximal
    regularizers are not accepted.

    Parameters
    ----------
    y : tensor
        Data of ``A.oshape``.
    A : LinearOperator
        The encoding operator.
    lambda_ : float, default=0.0
        Tikhonov weight on the image itself.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; without one the iteration starts at zero.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    terms : Tikhonov or iterable of Tikhonov, default=None
        Quadratic penalties :math:`w_i \| G_i x - b_i \|^2` added to the problem.
    maxiter : int, default=30
        Maximum number of iterations.
    tol : float, default=0.0
        Stop once the residual of the normal equations is at most
        ``tol * ||A^H y||``; zero runs every iteration.
    cclambda : float, default=0.0
        Weight of an identity added to the normal operator.
    precond : LinearOperator, default=None
        Left preconditioner :math:`M` from ``A.ishape`` to itself, positive
        definite.
    device : torch.device or str, default=None
        Where the vectors of the solve live; ``None`` solves where the data is.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``.

    Notes
    -----
    The solve is recorded for autograd when ``y`` requires a gradient; the
    backward pass is a second solve with the same normal operator.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, priors, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> y = A(x)
    >>> xhat = optim.cg(y, A, 0.0, maxiter=10)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.0
    """
    return CG(lambda_, **settings)(y, A, x0)


def cg_normal(b: torch.Tensor, A, lambda_=0.0, *, x0=None, **settings) -> torch.Tensor:
    r"""Solve the normal equations from a right-hand side ``b``.

    Solves :math:`(A^H A + \lambda I + \sum_i w_i G_i^H G_i)\, x = b`.

    :func:`cg` forms :math:`A^H y` from data; this takes the right-hand side
    ``b`` itself, which a splitting method needs when its x-update has a
    right-hand side of its own.  The biases of Tikhonov terms do not enter:
    they belong to ``b``.  No gradient is recorded.

    Parameters
    ----------
    b : tensor
        Right-hand side of ``A.ishape``.
    A : LinearOperator
        The encoding operator, whose normal is applied; an encoding built with
        ``toeplitz=True`` applies its point-spread convolution.
    lambda_ : float, default=0.0
        Tikhonov weight on the image itself.
    x0 : tensor, default=None
        Warm start of ``A.ishape``; zero when omitted.
    **settings
        Keyword settings, as for :func:`cg`.

    Returns
    -------
    torch.Tensor
        Complex64 solution of ``A.ishape``, on the device of ``b``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, optim, tools
    >>> x = tools.phantom(16)
    >>> A = linop.FFT((16, 16), axes=(-1, -2))
    >>> b = A.H(A(x))
    >>> xhat = optim.cg_normal(b, A, maxiter=10)
    >>> round(float((xhat - x).norm() / x.norm()), 2)
    0.0
    """
    return CG(lambda_, **settings).inverse(b, A, x0)


def pocs(y: torch.Tensor, projections, *, x0=None, **settings) -> torch.Tensor:
    """Projection onto convex sets: repeated sweeps of a list of projections.

    The function takes no encoding: the data and the sets belong to the
    projections.

    Parameters
    ----------
    y : tensor
        Fixes the shape, dtype and device of the zero start; its values are not
        read.
    projections : sequence
        Callables on a tensor, or :mod:`bartorch.priors` terms, as
        :class:`~bartorch.optim.POCSBlock` takes them.
    x0 : tensor, default=None
        Starting iterate; zero of ``y``'s shape when omitted.
    **settings
        Keyword settings, listed below.

    Other Parameters
    ----------------
    maxiter : int, default=50
        Number of sweeps of the projections.

    Returns
    -------
    torch.Tensor
        The iterate after the last sweep.

    Examples
    --------
    >>> import torch
    >>> from bartorch import optim
    >>> measured = torch.tensor([1.0, 0.0, 3.0, 0.0]).to(torch.complex64)
    >>> keep = measured != 0
    >>> optim.pocs(measured, [lambda k: torch.where(keep, measured, k)], maxiter=3).real
    tensor([1., 0., 3., 0.])
    """
    return POCS(projections, **settings)(y, None, x0)
