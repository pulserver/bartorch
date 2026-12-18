"""Partial-Fourier completion of an image: homodyne, or POCS against a phase."""

from __future__ import annotations

import numpy as np
import torch

import bartorch
from bartorch import optim
from bartorch.tools._process import homodyne

__all__ = ["partial_fourier", "partial_fourier_phase", "partial_fourier_range"]


def partial_fourier_range(sampled: torch.Tensor | np.ndarray, axis: int) -> tuple[int, int] | None:
    """Inclusive acquired range of a partial-Fourier axis, or ``None`` otherwise.

    Detects partial Fourier when the number of unacquired lines at an edge of
    the sampling mask exceeds the largest internal gap between acquired lines.
    The unpaired Nyquist sample (index zero of an even, centred grid) is
    excluded from that count.

    Parameters
    ----------
    sampled : torch.Tensor or numpy.ndarray
        Boolean sampling mask, True where a sample was acquired.
    axis : int
        Axis of ``sampled``.

    Returns
    -------
    tuple of int or None
        The acquired range, inclusive.

    Examples
    --------
    >>> import torch
    >>> from bartorch import apps
    >>> sampled = torch.zeros(16, 16, dtype=torch.bool)
    >>> sampled[:, :10] = True
    >>> partial_fourier_range(sampled, -1)
    (0, 9)
    """
    mask = sampled.cpu().numpy() if isinstance(sampled, torch.Tensor) else np.asarray(sampled)
    axis = axis % mask.ndim
    profile = mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis))
    lines = np.flatnonzero(profile)
    if lines.size < 2:
        return None
    gap = int(np.diff(lines).max()) - 1
    low, high = int(lines[0]), profile.size - 1 - int(lines[-1])
    unpaired = int(profile.size % 2 == 0 and low == high + 1)
    if max(low, high) - unpaired <= gap:
        return None
    return int(lines[0]), int(lines[-1])


def _partial_fourier(sampled: np.ndarray, axis: int) -> tuple[float, bool]:
    """The acquired fraction of ``axis`` and whether its high indices are the acquired side."""
    acquired = partial_fourier_range(sampled, axis)
    if acquired is None:
        return 1.0, False
    n = sampled.shape[axis]
    low, high = acquired[0], n - 1 - acquired[1]
    return (n - max(low, high)) / n, low > high


def partial_fourier_phase(image: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
    """Complex phase estimate from the conjugate-symmetric acquired region of
    k-space.

    The phase estimate is obtained by retaining only k-space locations whose
    conjugate counterpart is also in the acquired range along each
    partial-Fourier axis (the acquired ranges of the sampling mask). This is the phase
    model used by homodyne reconstruction.

    Parameters
    ----------
    image : torch.Tensor
        Complex image, the transform centred: the zero frequency is at index
        ``n // 2`` of each axis.
    sampled : torch.Tensor
        Boolean sampling mask, with the shape of ``image``.

    Returns
    -------
    torch.Tensor
        Complex64, the shape of ``image``.

    Raises
    ------
    ValueError
        If ``sampled`` and ``image`` differ in shape.

    Examples
    --------
    >>> import bartorch, torch
    >>> from bartorch import apps, tools
    >>> image = tools.phantom(32)
    >>> sampled = torch.zeros(32, 32, dtype=torch.bool)
    >>> sampled[:, :20] = True
    >>> partial = bartorch.ifft(bartorch.fft(image, (-1, -2)) * sampled, (-1, -2))
    >>> partial_fourier_phase(partial, sampled).shape
    torch.Size([32, 32])
    """
    if sampled.shape != image.shape:
        raise ValueError(
            f"sampled has shape {tuple(sampled.shape)}, not the image's {tuple(image.shape)}"
        )
    mask = sampled.cpu().numpy()
    kept = np.ones(mask.shape, dtype=bool)
    for axis in range(mask.ndim):
        lines = partial_fourier_range(mask, axis)
        if lines is None:
            continue
        inside = np.zeros(mask.shape[axis], dtype=bool)
        inside[lines[0] : lines[1] + 1] = True
        shape = [1] * mask.ndim
        shape[axis] = mask.shape[axis]
        kept = kept & inside.reshape(shape)
    axes = tuple(range(-1, -mask.ndim - 1, -1))
    # Index i of a centred axis of n points holds the conjugate of index
    # 2 (n // 2) - i, the mirror image shifted by one point where n is even.
    mirrored = np.roll(np.flip(kept), [1 - n % 2 for n in mask.shape], axis=axes)
    symmetric = torch.from_numpy((kept & mirrored).astype(np.float32)).to(image.device)
    kspace = bartorch.fft(image.to(torch.complex64), axes, unitary=True)
    low = bartorch.fft(kspace * symmetric, axes, inverse=True, unitary=True).reshape(image.shape)
    return torch.exp(1j * torch.angle(low)).to(torch.complex64)


def partial_fourier(
    image: torch.Tensor,
    sampled: torch.Tensor,
    *,
    method: str = "homodyne",
    phase: torch.Tensor | None = None,
    maxiter: int = 20,
) -> torch.Tensor:
    """Complete an image reconstructed from partial-Fourier k-space.

    Partial-Fourier axes are detected from the sampling mask by
    the acquired ranges of the sampling mask. Only these axes are completed.

    ``"homodyne"`` runs ``bart homodyne -I -C`` along each such axis with the
    acquired fraction of its lines, on the flipped image when the acquired
    side is the high indices; the result is real-valued, its phase estimated
    from the central lines and removed.  ``"pocs"`` alternates the projection
    onto images of ``phase`` (the real part along it) with the projection onto
    images that keep ``image``'s k-space within the acquired range, starting
    from ``image`` (Haacke et al., J Magn Reson 1991); the projection preserves
    the acquired range and estimates the missing lines from the phase
    constraint.

    Parameters
    ----------
    image : torch.Tensor
        Complex image ``([z,] y, x)`` reconstructed from the sampled k-space,
        its missing lines zero or filled by a prior.
    sampled : torch.Tensor
        Boolean sampling mask of that k-space, with the shape of ``image``;
        True where a sample was acquired.
    method : {"homodyne", "pocs"}, default="homodyne"
        Completion method.
    phase : torch.Tensor, default=None
        ``"pocs"`` only: unit-magnitude phase image of the shape of ``image``,
        for instance from a fully sampled reference; ``None`` takes
        :meth:`~bartorch.apps.PartialFourier.phase`.
    maxiter : int, default=20
        ``"pocs"`` only: projection sweeps.

    Returns
    -------
    torch.Tensor
        Complex64 image with the shape of ``image``.

    Raises
    ------
    ValueError
        If ``sampled`` and ``image`` differ in shape, ``method`` is neither
        method, or ``phase`` is given to ``"homodyne"``.

    Notes
    -----
    ``image``: The Fourier transform relating the two is centred: the zero frequency
    is at index ``n // 2`` of each axis.

    Examples
    --------
    >>> import torch, bartorch
    >>> from bartorch import apps
    >>> image = bartorch.tools.phantom(32)
    >>> sampled = torch.zeros(32, 32, dtype=torch.bool)
    >>> sampled[:, :24] = True                       # 24 of 32 readout lines
    >>> kspace = bartorch.fft(image, (-1, -2), unitary=True) * sampled
    >>> zero_filled = bartorch.fft(kspace, (-1, -2), inverse=True, unitary=True)
    >>> apps.partial_fourier(zero_filled, sampled).shape
    torch.Size([32, 32])
    >>> apps.partial_fourier(zero_filled, sampled, method="pocs", maxiter=5).dtype
    torch.complex64
    """
    if sampled.shape != image.shape:
        raise ValueError(
            f"sampled has shape {tuple(sampled.shape)}, not the image's {tuple(image.shape)}"
        )
    image = image.to(torch.complex64)
    if method == "pocs":
        if phase is None:
            phase = partial_fourier_phase(image, sampled)
        return _pocs(image, phase.to(torch.complex64), sampled, maxiter)
    if method != "homodyne":
        raise ValueError(f"method is 'homodyne' or 'pocs', not {method!r}")
    if phase is not None:
        raise ValueError("homodyne estimates its own phase; a phase is for method='pocs'")
    mask = sampled.cpu().numpy()
    for axis in range(image.ndim):
        acquired, high = _partial_fourier(mask, axis)
        if acquired == 1.0:
            continue
        # bart homodyne takes the acquired side at the low indices.
        if high:
            image = torch.flip(image, (axis,))
        image = homodyne(
            axis, acquired, image.contiguous(), image_domain=True, clear_unacquired=True
        ).reshape(image.shape)
        if high:
            image = torch.flip(image, (axis,))
    return image


def _acquired(image: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
    """``image`` with its k-space outside the acquired range of every partial-Fourier axis removed.

    The transform is centred and unitary over every axis of ``image``.
    """
    mask = sampled.cpu().numpy() if isinstance(sampled, torch.Tensor) else np.asarray(sampled)
    kept = np.ones(mask.shape, dtype=bool)
    for axis in range(mask.ndim):
        lines = partial_fourier_range(mask, axis)
        if lines is None:
            continue
        inside = np.zeros(mask.shape[axis], dtype=bool)
        inside[lines[0] : lines[1] + 1] = True
        shape = [1] * mask.ndim
        shape[axis] = mask.shape[axis]
        kept = kept & inside.reshape(shape)
    axes = tuple(range(-1, -mask.ndim - 1, -1))
    kspace = bartorch.fft(image, axes, unitary=True)
    kspace = kspace * torch.from_numpy(kept).to(kspace.device)
    return bartorch.fft(kspace, axes, inverse=True, unitary=True).reshape(image.shape)


def _merge(image: torch.Tensor, constrained: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
    """``image``'s k-space within the acquired range, ``constrained``'s outside it (Margosian)."""
    constrained = constrained.to(image.dtype)
    return _acquired(image, sampled) + constrained - _acquired(constrained, sampled)


def _pocs(image, phase, sampled, maxiter: int) -> torch.Tensor:
    def along_phase(x):
        return phase * (x * phase.conj()).real.to(x.dtype)

    def consistent(x):
        return _merge(image, x, sampled)

    return optim.pocs(image, [along_phase, consistent], x0=image, maxiter=maxiter)


class PartialFourier:
    """Partial Fourier phase estimation and completion for a fixed sampling mask.

    Parameters
    ----------
    sampling_mask : array_like
        Boolean mask of acquired k-space samples.

    Examples
    --------
    >>> import torch
    >>> from bartorch.apps import PartialFourier
    >>> mask = torch.ones(8, 8, dtype=torch.bool)
    >>> model = PartialFourier(mask)
    >>> model.axes
    ()
    """

    def __init__(self, sampling_mask):
        self.sampling_mask = torch.as_tensor(sampling_mask, dtype=torch.bool).clone()
        self.ranges = tuple(
            partial_fourier_range(self.sampling_mask, axis)
            for axis in range(self.sampling_mask.ndim)
        )
        self.axes = tuple(axis for axis, bounds in enumerate(self.ranges) if bounds is not None)

    def phase(self, image):
        """Estimate complex phase from the conjugate-symmetric sampled region.

        Parameters
        ----------
        image : torch.Tensor
            Image reconstructed from acquired k-space.

        Returns
        -------
        torch.Tensor
            Complex unit phase on the image grid.
        """
        return partial_fourier_phase(image, self.sampling_mask.to(image.device))

    def complete(self, image, *, method="homodyne", phase=None, maxiter=20):
        """Complete a reconstructed image by homodyne or POCS.

        Parameters
        ----------
        image : torch.Tensor
            Image reconstructed from acquired k-space.
        method : str, default='homodyne'
            Homodyne or POCS completion.
        phase : torch.Tensor, default=None
            Precomputed unit phase for POCS.
        maxiter : int, default=20
            POCS iteration count.

        Returns
        -------
        torch.Tensor
            Completed image.
        """
        return partial_fourier(
            image, self.sampling_mask.to(image.device), method=method, phase=phase, maxiter=maxiter
        )
