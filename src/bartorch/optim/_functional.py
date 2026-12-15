"""The solvers as functions, for a reconstruction written in one expression.

Each function constructs the corresponding solver and calls it;
``optim.fista(y, A, term, maxiter=30)`` is ``optim.FISTA(term, maxiter=30)(y, A)``.
"""

from __future__ import annotations

import torch

from bartorch.optim._linear import ADMM, CG, FISTA, IST, PRIDU
from bartorch.optim._pocs import POCS

__all__ = ["admm", "cg", "fista", "ist", "pocs", "pridu"]


def ist(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings):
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
        Settings of :class:`~bartorch.optim.IST`, among them ``maxiter``
        (30), ``step`` and ``eigen``.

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


def fista(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings):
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
        Settings of :class:`~bartorch.optim.FISTA`, among them ``maxiter``
        (30), ``step`` and ``eigen``.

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


def admm(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings):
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
        Settings of :class:`~bartorch.optim.ADMM`, among them ``maxiter``
        (30), ``rho`` and ``cg_maxiter`` (10).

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


def pridu(y: torch.Tensor, A, regularizers=None, *, x0=None, **settings):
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
        Settings of :class:`~bartorch.optim.PRIDU`, among them ``maxiter``
        (30), ``step`` and ``sigma_tau_ratio``.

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


def cg(y: torch.Tensor, A, lambda_: float = 0.0, *, x0=None, **settings):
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
        Settings of :class:`~bartorch.optim.CG`, among them ``terms``,
        ``maxiter`` (30) and ``tol``.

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


def pocs(y: torch.Tensor, projections, *, x0=None, **settings):
    """Projection onto convex sets in one call: ``optim.POCS(projections, **settings)(y, x0=x0)``.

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
        Settings of :class:`~bartorch.optim.POCS`: ``maxiter`` (50).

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
