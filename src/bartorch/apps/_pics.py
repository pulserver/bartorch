"""``pics`` as a pipeline: the encoding, the terms and the iteration."""

from __future__ import annotations

from collections.abc import Iterable

import torch

import bartorch
from bartorch import linop, optim, tools
from bartorch.priors import Regularizer

__all__ = ["image_shape", "pics"]

#: BART's own ``-i`` default (pics.c:82).
_MAXITER = 30

#: Which iteration ``italgo_choose`` (grecon/italgo.c) picks from the terms,
#: by the letter each term carries as its ``kind``.  A term not named here makes the
#: iteration FISTA when it is the first and ADMM when it is not.
_ALWAYS_ADMM = frozenset({"T", "G", "C", "V", "R1", "R2"})
_ALWAYS_NIHT = frozenset({"H", "N"})
#: An l2 penalty on the image leaves the choice where it was.
_KEEPS = frozenset({"Q"})


class _NIHT:
    """BART's ``niht``, which ``pics`` selects for hard-thresholding terms; it cannot run.

    ``niht`` applies the normal operator in place -- ``iter_op_call(op, g, g)``
    at ``iter/niht.c:85`` and ``:212`` -- while the operator ``lsqr2`` supplies
    asserts that its arguments are not aliased, ``args[0] != args[1]`` at
    ``iter/lsqr.c:60``, so every NIHT solve ends in that assertion.
    """

    def __init__(self, regularizers, *, maxiter: int = _MAXITER, **settings):
        for term in regularizers:
            if term.kind not in _ALWAYS_NIHT:
                raise TypeError(f"NIHT takes WaveletNIHT and ImageNIHT terms, not {term!r}")
        self.regularizers = list(regularizers)

    def __call__(self, y, A, x0=None):
        raise NotImplementedError(
            "BART's NIHT cannot run: `niht` applies the normal operator in place "
            "(iter/niht.c:85, :212) and the operator `lsqr2` hands it asserts that it "
            "is not (iter/lsqr.c:60), so every solve ends in an assertion; it needs a "
            "BART fix.  WaveletNIHT and ImageNIHT terms still reach BART's pics command, "
            "which catches the assertion rather than ending the process"
        )


def _niht(y, A, regularizers=None, *, x0=None, **settings):
    return _NIHT(regularizers, **settings)(y, A, x0)


_SOLVERS = {
    "cg": optim.cg,
    "ist": optim.ist,
    "fista": optim.fista,
    "admm": optim.admm,
    "pridu": optim.pridu,
    "niht": _niht,
}


def _terms(regularizers: Regularizer | Iterable[Regularizer] | None) -> list[Regularizer]:
    if regularizers is None:
        return []
    if isinstance(regularizers, Regularizer):
        return [regularizers]
    return list(regularizers)


def _chosen(terms: list[Regularizer]) -> str:
    """The iteration ``pics`` selects for these terms, when none was named."""
    algorithm = "cg"
    for position, term in enumerate(terms):
        letter = term.kind
        if letter in _KEEPS:
            continue
        if letter in _ALWAYS_NIHT:
            algorithm = "niht"
        elif letter in _ALWAYS_ADMM:
            algorithm = "admm"
        else:
            algorithm = "fista" if position == 0 else "admm"
    return algorithm


def image_shape(
    kspace: torch.Tensor, sensitivities: torch.Tensor, traj: torch.Tensor | None = None
) -> tuple[int, ...]:
    """Image shape :func:`pics` reconstructs for these arguments.

    On a grid, the shape of ``kspace`` without the coil axis (and without a
    sets axis of one); along a trajectory, the shape of ``sensitivities``
    without the coil axis.
    """
    if traj is not None:
        maps = sensitivities.squeeze(1) if sensitivities.ndim > 3 else sensitivities
        return tuple(maps.shape[1:])
    if kspace.ndim > 3 and kspace.shape[1] == 1:
        return tuple(kspace.shape[2:])
    return tuple(kspace.shape[1:])


def pics(
    kspace: torch.Tensor,
    sensitivities: torch.Tensor,
    *,
    regularizers: Regularizer | Iterable[Regularizer] | None = None,
    l2: float | None = None,
    solver: str | None = None,
    maxiter: int | None = None,
    step: float | None = None,
    admm_rho: float | None = None,
    cg_maxiter: int | None = None,
    traj: torch.Tensor | None = None,
    pattern: torch.Tensor | None = None,
    basis: torch.Tensor | None = None,
    initial: torch.Tensor | None = None,
    toeplitz: bool | None = None,
    eigen_step: bool = False,
    scaling: float | None = None,
    rescale: bool = True,
) -> torch.Tensor:
    """Parallel-imaging compressed-sensing reconstruction, BART's ``pics -S``.

    Applies the sampling pattern or weights, converts Cartesian measurements to
    BART's uncentred convention, and normalizes the data. The inverse problem is
    solved with an encoding from :mod:`bartorch.linop` and a solver from
    :mod:`bartorch.optim`. Regularization weights refer to normalized data; by
    default the returned image is rescaled to the input intensity units. The
    implementation is tested against BART's ``pics`` command for supported
    configurations.

    Parameters
    ----------
    kspace : torch.Tensor
        k-space, C order: ``(coils, z, y, x)`` on a grid,
        ``(coils, *encoding, shots, samples)`` along a trajectory.
    sensitivities : torch.Tensor
        Coil sensitivities ``(coils, [1,] z, y, x)``, as
        :func:`~bartorch.tools.ecalib` returns them.
    regularizers : Regularizer or iterable of Regularizer, default=None
        Terms from :mod:`bartorch.priors`; their axes index the image.
    l2 : float, default=None
        Tikhonov weight.
    solver : {'cg', 'ist', 'fista', 'admm', 'pridu', 'niht'}, default=None
        Solver selection. ``None`` follows BART's default (ADMM if
        ``admm_rho`` is specified, otherwise based on the regularizers).
        ``'niht'`` is not implemented.
    maxiter : int, default=None
        Iterations; ``None`` is BART's 30.
    step : float, default=None
        Step size of the gradient iterations.
    admm_rho : float, default=None
        ADMM penalty.
    cg_maxiter : int, default=None
        Conjugate-gradient iterations inside each ADMM step.
    traj : torch.Tensor, default=None
        Trajectory ``(..., samples, 3)`` in grid units; selects the
        non-Cartesian encoding.
    pattern : torch.Tensor, default=None
        Sampling pattern. On a grid, ``None`` takes the support of ``kspace``.
    basis : torch.Tensor, default=None
        Temporal subspace basis, for non-Cartesian data only. This wrapper
        does not infer a coefficient axis; use an explicit
        :class:`~bartorch.linop.NoncartesianSense` instead.
    initial : torch.Tensor, default=None
        Starting image, in the units of the result: of ``kspace``
        with ``rescale``, of the scaled data without.
    toeplitz : bool, default=None
        Along a trajectory, ``False`` applies the NUFFT and its adjoint instead
        of the normal operator's Toeplitz convolution (``--no-toeplitz``);
        ``None`` keeps the convolution.  Ignored on a grid.
    eigen_step : bool, default=False
        Step size from the largest eigenvalue of the normal operator, by 30
        power iterations.  The start vector comes from BART's
        process-global generator, so repeated runs in one process differ.
    scaling : float, default=None
        Data scaling; ``None`` or zero estimates it with
        :func:`bartorch.optim.data_scaling`, and an estimate of zero is
        replaced by one.
    rescale : bool, default=True
        Multiply the image by the scaling.  ``False`` returns the
        image of the scaled data.

    Returns
    -------
    torch.Tensor
        Reconstructed image on the spatial grid defined by the sensitivity maps.

    Raises
    ------
    ValueError
        If ``solver`` is unknown; if ``basis`` is given on a grid; if ``'cg'``
        gets more than one L2 term, or both ``l2`` and an L2 term; if
        ``eigen_step`` is set with ``'cg'``; if ``'ist'`` or ``'fista'`` gets a
        first term over a transform other than the identity, such as
        :class:`~bartorch.priors.FourierL1`, which the command would threshold
        on the image itself (``'admm'`` and ``'pridu'`` take it).

    NotImplementedError
        If ``solver='niht'``.

    Notes
    -----
    Without ``solver``, the algorithm follows BART's ``pics``: no term or an
    L2 term alone gives conjugate gradients; total variation, terms with a
    transform, and any second term select ADMM; other first terms select
    FISTA. Normalized iterative hard thresholding (NIHT) is unavailable.

    For temporal subspace reconstruction, construct an explicit
    :class:`~bartorch.linop.NoncartesianSense` with an image shape containing
    the coefficient axis and use a solver from :mod:`bartorch.optim`. The
    ``pics`` wrapper currently derives its image shape from the sensitivity
    maps and does not infer the coefficient axis from the basis.

    ``pattern``: Along a trajectory it weights the data term, ``||W (A x - y)||^2``,
    and is typically the square root of :func:`~bartorch.estimate_density`.

    Examples
    --------
    >>> from bartorch import apps, priors, tools
    >>> kspace = tools.phantom(32, coils=4, kspace=True)
    >>> maps = tools.ecalib(kspace, maps=1)[:, 0]
    >>> apps.pics(kspace, maps, l2=0.01, maxiter=20).shape
    torch.Size([32, 32])
    >>> apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005)).shape
    torch.Size([32, 32])
    """
    terms = _terms(regularizers)
    if solver is None:
        solver = "admm" if admm_rho is not None else _chosen(terms)
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {sorted(_SOLVERS)}, got {solver!r}")

    # Conjugate gradients has no proximal step, so an l2 penalty on the image
    # is its Tikhonov weight rather than a term of its own.  `opt_reg_configure`
    # (grecon/optreg.c:386) makes the two the same thing from the other side:
    # `-r` without a `-R` becomes exactly the `L2IMG` that `-R Q:` names.
    tikhonov = [term for term in terms if term.kind == "Q"]
    if solver == "cg" and tikhonov:
        if len(tikhonov) > 1:
            raise ValueError("cg takes one l2 penalty, not several")
        if l2 is not None:
            raise ValueError("the l2 weight is given once: as l2, or as an L2 term")
        l2 = tikhonov[0].weight
        terms = [term for term in terms if term.kind != "Q"]

    maps = sensitivities.squeeze(1) if sensitivities.ndim > 3 else sensitivities

    shape = image_shape(kspace, sensitivities, traj)

    if traj is None:
        if basis is not None:
            raise ValueError(
                "basis applies along a trajectory; on a grid there is no subspace encoding"
            )
        if pattern is None:
            pattern = tools.pattern(kspace)
        measured = bartorch.fftmod(kspace * pattern, axes=(-1, -2, -3), inverse=True)
        encoding = linop.CartesianSense(maps, shape, coil_batch=0, modulated=True)
        A = linop.Sampling(pattern.squeeze(), encoding.oshape) @ encoding
        scale = scaling or optim.data_scaling(measured) or 1.0
        data = (measured * (1.0 / scale)).squeeze(1)
    else:
        # `toeplitz` defaults to the normal operator's convolution, which is
        # what the application uses; None means nobody asked.
        # Off the grid the weights are a diagonal of the encoding, as `pics -p`
        # hands them to `nufft_create2`, so the data term is |W (A x - y)|^2.
        off_grid: dict[str, object] = {"traj": traj, "basis": basis, "weights": pattern}
        if toeplitz is not None:
            off_grid["toeplitz"] = toeplitz
        A = linop.NoncartesianSense(maps, shape, **off_grid)
        measured = kspace if pattern is None else kspace * pattern
        # Off the grid the scaling comes from the spread of the adjoint
        # reconstruction, so it is estimated over the samples in the layout
        # the application hands them in: a trailing readout axis of one.
        scale = scaling or optim.data_scaling(measured[..., None], A=A) or 1.0
        data = measured * (1.0 / scale)

    extra: dict[str, object] = {}
    if step is not None:
        extra["step"] = step
    if admm_rho is not None:
        extra["rho"] = admm_rho
    if cg_maxiter is not None:
        extra["cg_maxiter"] = cg_maxiter
    if solver == "pridu":
        extra["sigma_tau_ratio"] = scale
    if eigen_step:
        if solver == "cg":
            raise ValueError("eigen_step scales a gradient step, which cg does not take")
        extra["eigen"] = True

    if solver in ("ist", "fista") and terms and not terms[0].transform_is_identity(A.ishape):
        # `pics` hands these two iterations no transforms (`trafos_cond` in
        # pics.c), so the application thresholds the image itself for a term
        # over a transform; the iteration refuses instead.
        raise ValueError(
            f"{solver} applies the proximal operator of {terms[0]!r} to the image, without "
            "the transform the term penalizes; solver='admm' or solver='pridu' applies it"
        )
    iteration = _SOLVERS[solver]
    arguments = [] if solver == "cg" else [terms]
    if solver == "cg" and l2 is not None:
        arguments = [l2]
    settings = {"maxiter": _MAXITER if maxiter is None else maxiter, **extra}
    if not rescale:
        return iteration(data, A, *arguments, x0=initial, **settings)
    if initial is not None:
        initial = initial * (1.0 / scale)
    return iteration(data, A, *arguments, x0=initial, **settings) * scale
