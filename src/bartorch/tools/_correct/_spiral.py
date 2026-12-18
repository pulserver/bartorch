"""Off-resonance deblurring of spiral images by a separable factorization of the transfer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

__all__ = [
    "ReadoutTiming",
    "SpiralTransfer",
    "deblur",
    "fit_transfer",
]

Backend = Literal["auto", "fft", "conv"]


@dataclass(frozen=True)
class ReadoutTiming:
    """Readout time of a spiral arm as a function of the squared k-space radius.

    Parameters
    ----------
    squared_radius : numpy.ndarray
        Uniform grid on ``[0, 1]`` of :math:`|k|^2 / k_{max}^2`.
    times : numpy.ndarray
        Readout time at each grid point, as a fraction of ``duration``.
    density : numpy.ndarray
        Number of trajectory samples per grid interval, the weight of the fit
        in :class:`SpiralTransfer`.
    duration : float
        Readout duration, in seconds.

    Examples
    --------
    >>> import numpy as np
    >>> from bartorch.tools import ReadoutTiming
    >>> time = np.linspace(0.0, 1.0, 400)
    >>> angle = 20 * np.pi * time
    >>> arm = time[:, None] ** 0.6 * np.stack([np.cos(angle), np.sin(angle)], 1)
    >>> timing = ReadoutTiming.from_trajectory(arm, duration=6e-3)
    >>> timing.duration
    0.006
    """

    squared_radius: np.ndarray
    times: np.ndarray
    density: np.ndarray
    duration: float

    @classmethod
    def from_trajectory(
        cls,
        trajectory: np.ndarray,
        duration: float,
        *,
        points: int = 512,
    ) -> ReadoutTiming:
        """Time map of one readout arm whose samples are uniform in time.

        Parameters
        ----------
        trajectory : array_like
            k-space positions of one arm, ``(samples, ndim)``, in any unit.
        duration : float
            Readout duration, in seconds.
        points : int, default=512
            Size of the uniform squared-radius grid.

        Returns
        -------
        ReadoutTiming

        Raises
        ------
        ValueError
            If the radius is not monotonic in time, so that time is not a
            function of :math:`|k|`; an out-in arm is split into its two
            halves, each fitted and deblurred separately.
        """
        trajectory = np.asarray(
            trajectory.detach().cpu() if isinstance(trajectory, torch.Tensor) else trajectory,
            dtype=float,
        )
        if trajectory.ndim != 2:
            raise ValueError(f"expected (samples, ndim), got {trajectory.shape}")
        radius = np.linalg.norm(trajectory, axis=1)
        step = np.diff(radius)
        tolerance = 1e-6 * max(radius.max(), 1.0)
        if not (np.all(step >= -tolerance) or np.all(step <= tolerance)):
            raise ValueError(
                "readout radius is not monotonic, so time is not a function of "
                "|k|; split an out-in arm and deblur each half separately"
            )
        peak = radius.max()
        if peak <= 0:
            raise ValueError("trajectory has zero extent")

        squared = (radius / peak) ** 2
        sample_times = np.linspace(0.0, 1.0, len(radius))
        grid = np.linspace(0.0, 1.0, points)
        order = np.argsort(squared)
        times = np.interp(grid, squared[order], sample_times[order])
        edges = np.linspace(0.0, 1.0, points + 1)
        density = np.histogram(squared, bins=edges)[0].astype(float)
        return cls(grid, times, np.maximum(density, 1e-6), float(duration))


@dataclass(frozen=True, init=False)
class SpiralTransfer:
    r"""Low-rank factorization of the off-resonance transfer of a spiral readout.

    .. math:: e^{-2\pi i f t(k)} \approx \sum_m a_m(f)\, h_m(k)

    with :math:`t(k)` the readout time at which :math:`k` is sampled.  The
    field map enters only through the per-voxel weights :math:`a_m(f)`, and
    each term is one k-space multiply of the image by :math:`h_m`.  Two bases
    are available:

    * multifrequency interpolation (MFI) [1]_, with demodulation frequencies
      :math:`f_m`: :math:`h_m(k) = e^{-2\pi i f_m t(k)}`, the image
      demodulated at :math:`f_m`;
    * a separable basis, with complex rates :math:`\alpha_m`:
      :math:`h_m(k) = e^{\alpha_m |k|^2 / k_{max}^2}`, a product over the axes,
      so that each term is also a separable convolution of the image.

    As :math:`|k|` is invariant under rotation, one factorization serves every
    interleaf of a rotated 2D spiral or 3D spiral-projection acquisition.

    Parameters
    ----------
    timing : ReadoutTiming
        Readout time map.
    band : float
        Maximum absolute off-resonance frequency in Hz.
    terms : int, default=None
        Number of terms, or fit to the requested tolerance.
    tolerance : float, default=1e-2
        Relative density-weighted RMS error target.
    frequencies : int, default=65
        Number of tabulated off-resonance frequencies.
    method : str, default="mfi"
        Multifrequency interpolation or "separable" basis.

    References
    ----------
    .. [1] Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast
       off-resonance correction. Magn Reson Med 37(5):785-792 (1997).

    Examples
    --------
    >>> import numpy as np
    >>> from bartorch.tools import SpiralTransfer
    >>> frequencies = np.linspace(-100.0, 100.0, 5)
    >>> transfer = SpiralTransfer.from_factors(
    ...     np.zeros(1, dtype=complex), np.ones((1, 5)), frequencies
    ... )
    >>> transfer.weights.shape
    (1, 5)
    """

    rates: np.ndarray | None
    weights: np.ndarray
    frequencies: np.ndarray
    demodulation: np.ndarray | None = None
    timing: ReadoutTiming | None = None

    def __init__(self, timing, *, band, terms=None, tolerance=1e-2, frequencies=65, method="mfi"):
        fit = fit_transfer(
            timing,
            band=band,
            terms=terms,
            tolerance=tolerance,
            frequencies=frequencies,
            method=method,
        )
        for name in ("rates", "weights", "frequencies", "demodulation", "timing"):
            object.__setattr__(self, name, getattr(fit, name))

    @classmethod
    def from_factors(cls, rates, weights, frequencies, *, demodulation=None, timing=None):
        """Restore a fitted separable or multifrequency transfer factorization.

        Parameters
        ----------
        rates : numpy.ndarray or None
            Separable complex rates.
        weights : numpy.ndarray
            Frequency-dependent basis weights.
        frequencies : numpy.ndarray
            Tabulated frequencies in Hz.
        demodulation : numpy.ndarray or None, default=None
            MFI demodulation frequencies.
        timing : ReadoutTiming or None, default=None
            Readout timing for MFI.

        Returns
        -------
        SpiralTransfer
            Restored factorization.
        """
        obj = cls.__new__(cls)
        for name, value in zip(
            ("rates", "weights", "frequencies", "demodulation", "timing"),
            (rates, weights, frequencies, demodulation, timing),
        ):
            object.__setattr__(obj, name, value)
        obj.__post_init__()
        return obj

    def apply(self, image, field_map, *, backend="auto"):
        """Deblur a reconstructed image using its off-resonance field map in Hz.

        Parameters
        ----------
        image : torch.Tensor
            Reconstructed spiral image.
        field_map : torch.Tensor
            Off-resonance field map in Hz.
        backend : str, default='auto'
            Deblurring implementation.

        Returns
        -------
        torch.Tensor
            Deblurred image.
        """
        return deblur(image, field_map, self, backend=backend)

    def __post_init__(self):
        if (self.rates is None) == (self.demodulation is None):
            raise ValueError("give either rates (separable) or demodulation frequencies (MFI)")
        if self.demodulation is not None and self.timing is None:
            raise ValueError("demodulation frequencies need the timing they are evaluated on")

    @property
    def separable(self) -> bool:
        """Whether each term's k-space factor is a product over the axes."""
        return self.rates is not None

    @property
    def terms(self) -> int:
        """Number of terms."""
        return int(self.weights.shape[0])

    @property
    def amplification(self) -> float:
        r"""Largest :math:`\sum_m |a_m(f)|` over the tabulated frequencies.

        The transfer has unit modulus, so a value much above one means nearly
        cancelling terms, whose residual is amplified by about this factor.  It
        grows with the phase accrued over the readout and can be large while
        :meth:`error` is small.
        """
        return float(np.abs(self.weights).sum(axis=0).max())

    def error(self, timing: ReadoutTiming) -> float:
        """Largest density-weighted RMS error of the factorization over the frequencies.

        Parameters
        ----------
        timing : ReadoutTiming
            The time map the transfer was fitted to.

        Returns
        -------
        float
            The error, relative to the unit modulus of the transfer.
        """
        exact = _exact_transfer(timing, self.frequencies)
        fitted = self._profiles(timing) @ self.weights
        weight = timing.density[:, None]
        residual = np.sum(weight * np.abs(fitted - exact) ** 2, axis=0)
        return float(np.sqrt(residual / timing.density.sum()).max())

    def _profiles(self, timing: ReadoutTiming) -> np.ndarray:
        """The k-space factors on the squared-radius grid of ``timing``, ``(points, terms)``."""
        if self.separable:
            return np.exp(np.outer(timing.squared_radius, self.rates))
        return _exact_transfer(timing, self.demodulation)


def _exact_transfer(timing: ReadoutTiming, frequencies: np.ndarray) -> np.ndarray:
    """Off-resonance transfer on the (squared radius, frequency) grid."""
    cycles = np.asarray(frequencies, dtype=float) * timing.duration
    return np.exp(-2j * np.pi * np.outer(timing.times, cycles))


Method = Literal["mfi", "separable"]


def fit_transfer(
    timing: ReadoutTiming,
    *,
    band: float,
    terms: int | None = None,
    tolerance: float = 1e-2,
    frequencies: int = 65,
    method: Method = "mfi",
) -> SpiralTransfer:
    r"""Fit a :class:`SpiralTransfer` to a readout's time map.

    With ``method="mfi"`` the basis is the transfer at ``terms`` demodulation
    frequencies spaced uniformly over ``[-band, band]``, as in multifrequency
    interpolation [1]_ and Gadgetron's ``MFIOperator``.  With
    ``method="separable"`` the rates are shared by every frequency and found
    by multi-snapshot ESPRIT over the columns of the exact transfer, with
    growing terms made purely oscillatory.  Either way the weights are the
    density-weighted least-squares fit at each frequency, which is the
    least-squares fit over the readout's samples.

    MFI is close to the truncated-SVD factorization of the same rank and
    well conditioned.  The separable basis is what the ``"conv"`` backend of
    :func:`deblur` needs; for an Archimedean spiral, whose readout time is
    proportional to :math:`|k|`, it needs more terms than MFI for the same
    :meth:`SpiralTransfer.error`, and has a larger
    :attr:`SpiralTransfer.amplification`.

    Parameters
    ----------
    timing : ReadoutTiming
        Time map of the readout.
    band : float
        Half-width of the off-resonance range, in Hz.
    terms : int, default=None
        Number of terms, each one k-space multiply or separable convolution in
        :func:`deblur`.  ``None`` searches for the fewest within
        ``tolerance``; see Notes.
    tolerance : float, default=0.01
        Largest :meth:`SpiralTransfer.error` accepted when ``terms`` is
        ``None``; ignored otherwise.
    frequencies : int, default=65
        Number of tabulated frequencies spanning ``[-band, band]``.
    method : {"mfi", "separable"}, default='mfi'
        The k-space basis, as described in :class:`SpiralTransfer`.

    Returns
    -------
    SpiralTransfer
        The factorization; :meth:`SpiralTransfer.error` and
        :attr:`SpiralTransfer.amplification` report its quality.

    Raises
    ------
    ValueError
        If ``terms`` is below one or ``method`` is unknown.

    Notes
    -----
    Without ``terms``, the search starts from
    :math:`\lceil 2.5\, \Delta f\, T \rceil` rounded up to an odd number,
    with :math:`\Delta f` the band and :math:`T` the readout duration, which is
    the number of frequencies of Gadgetron's ``MFIOperator``, and adds one
    term at a time until the error is within ``tolerance`` or 64 terms are
    reached.

    References
    ----------
    .. [1] Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast
       off-resonance correction. Magn Reson Med 37(5):785-792 (1997).

    Examples
    --------
    >>> import numpy as np
    >>> from bartorch.tools import ReadoutTiming
    >>> time = np.linspace(0.0, 1.0, 400)
    >>> angle = 20 * np.pi * time
    >>> arm = time[:, None] ** 0.6 * np.stack([np.cos(angle), np.sin(angle)], 1)
    >>> timing = ReadoutTiming.from_trajectory(arm, duration=6e-3)
    >>> transfer = fit_transfer(timing, band=120.0, terms=4)
    >>> transfer.error(timing) < 0.1
    True
    """
    if method not in ("mfi", "separable"):
        raise ValueError(f"method must be 'mfi' or 'separable', not {method!r}")
    if terms is not None:
        if terms < 1:
            raise ValueError("terms must be at least 1")
        return _fit(timing, band, terms, frequencies, method)
    count = max(int(np.ceil(2.5 * band * timing.duration)), 1)
    count += 1 - count % 2
    while True:
        transfer = _fit(timing, band, count, frequencies, method)
        if count >= _MOST_TERMS or transfer.error(timing) <= tolerance:
            return transfer
        count += 1


_MOST_TERMS = 64


def _fit(timing: ReadoutTiming, band: float, terms: int, frequencies: int, method: str):
    grid = timing.squared_radius
    tabulated = np.linspace(-band, band, frequencies)
    exact = _exact_transfer(timing, tabulated)
    if method == "mfi":
        rates, demodulation = None, np.linspace(-band, band, terms) if terms > 1 else np.zeros(1)
        basis = _exact_transfer(timing, demodulation)
    else:
        rates, demodulation = _shared_rates(grid, exact, terms), None
        basis = np.exp(np.outer(grid, rates))
    root = np.sqrt(timing.density)[:, None]
    weights = np.linalg.lstsq(root * basis, root * exact, rcond=None)[0]
    return SpiralTransfer.from_factors(
        rates,
        weights,
        tabulated,
        demodulation=demodulation,
        timing=timing if demodulation is not None else None,
    )


def _shared_rates(grid: np.ndarray, exact: np.ndarray, terms: int) -> np.ndarray:
    """Rates of the dominant exponentials common to every frequency column.

    Multi-snapshot ESPRIT: every column is a sum of exponentials in the squared
    radius, so the columns share a signal subspace and one shift-invariance
    solve gives rates that serve the whole band.
    """
    window = len(grid) // 2
    blocks = [
        np.lib.stride_tricks.sliding_window_view(column, window)[:window] for column in exact.T
    ]
    subspace = np.linalg.svd(np.hstack(blocks), full_matrices=False)[0][:, :terms]
    shift = np.linalg.lstsq(subspace[:-1], subspace[1:], rcond=None)[0]
    poles = np.linalg.eigvals(shift).astype(complex)
    step = grid[1] - grid[0]
    rates = np.log(np.where(np.abs(poles) > 0, poles, 1.0)) / step
    # A growing term would amplify the corners of the Cartesian grid, which lie
    # outside the sampled sphere and carry no measured signal.
    return np.where(rates.real > 0, 1j * rates.imag, rates)


def _axis_factors(
    rate: complex,
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """One-dimensional k-space factors whose product is ``exp(rate * u)``.

    Kept as separate axis factors so the full ``u`` volume is never formed.
    """
    factors = []
    for axis, length in enumerate(shape):
        coordinate = torch.fft.fftfreq(length, device=device) * 2.0
        factor = torch.exp(rate * coordinate.to(dtype) ** 2)
        view = [1] * len(shape)
        view[axis] = length
        factors.append(factor.reshape(view))
    return factors


def _term_weights(transfer: SpiralTransfer, term: int, field_map: torch.Tensor) -> torch.Tensor:
    """Per-voxel weight of one term, interpolated over the field map."""
    frequencies = transfer.frequencies
    spacing = frequencies[1] - frequencies[0]
    position = (field_map - float(frequencies[0])) / float(spacing)
    position = position.clamp(0, len(frequencies) - 1)
    lower = position.floor().clamp(max=len(frequencies) - 2)
    fraction = (position - lower).to(field_map.dtype)
    index = lower.long()
    table = torch.as_tensor(transfer.weights[term], device=field_map.device).to(
        _complex_for(field_map.dtype)
    )
    return torch.lerp(table[index], table[index + 1], fraction.to(table.dtype))


def _complex_for(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def _real_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.complex128 else torch.float32


def deblur(
    image: torch.Tensor,
    field_map: torch.Tensor,
    transfer: SpiralTransfer,
    *,
    backend: Backend = "auto",
) -> torch.Tensor:
    r"""Remove off-resonance blur from a reconstructed spiral image.

    The result is :math:`\sum_m a_m(f(r))\, (h_m * x)(r)`, with :math:`h_m`
    the image-domain kernel of term :math:`m` of ``transfer`` and the weights
    linearly interpolated at each voxel's frequency :math:`f(r)`.
    :math:`|k| / k_{max}` is the k-space coordinate normalized to one at the
    Nyquist edge of each axis: the arm ``transfer`` was fitted to is taken to
    reach the edge of the image's grid.

    Parameters
    ----------
    image : torch.Tensor
        Complex image ``(..., *spatial)``, 2D or 3D, with the spatial axes
        those of ``field_map``.
    field_map : torch.Tensor
        Off-resonance frequency at each voxel, in Hz, ``(*spatial)``.
    transfer : SpiralTransfer
        Factorization from :class:`SpiralTransfer`.
    backend : {"auto", "fft", "conv"}, default='auto'
        ``"fft"``: each term a k-space multiply.  ``"conv"``: a separable
        circular convolution, for a separable ``transfer`` and a CUDA image
        with Triton installed.  ``"auto"``: ``"conv"`` where it applies.

    Returns
    -------
    torch.Tensor
        The deblurred image, of the shape and dtype of ``image``.

    Raises
    ------
    ValueError
        If ``image`` is not complex, its spatial shape is not that of
        ``field_map``, or ``backend="conv"`` is asked of an MFI ``transfer``.

    Notes
    -----
    The ``"conv"`` kernels are truncated, per axis, to the taps holding all
    but 1e-5 of their energy.  Peak memory is one accumulator and one working
    volume, and for MFI one real volume of readout times, independent of the
    number of terms.

    Examples
    --------
    >>> import numpy as np, torch
    >>> from bartorch.tools import ReadoutTiming
    >>> time = np.linspace(0.0, 1.0, 400)
    >>> angle = 20 * np.pi * time
    >>> arm = time[:, None] ** 0.6 * np.stack([np.cos(angle), np.sin(angle)], 1)
    >>> timing = ReadoutTiming.from_trajectory(arm, duration=6e-3)
    >>> transfer = fit_transfer(timing, band=120.0, terms=4)
    >>> image = torch.rand(32, 32, dtype=torch.complex128)
    >>> deblur(image, torch.zeros(32, 32, dtype=torch.float64), transfer).shape
    torch.Size([32, 32])
    """
    if not image.is_complex():
        raise ValueError("image must be complex")
    spatial = field_map.ndim
    axes = tuple(range(image.ndim - spatial, image.ndim))
    if image.shape[-spatial:] != field_map.shape:
        raise ValueError(
            f"image spatial shape {tuple(image.shape[-spatial:])} does not match "
            f"field map {tuple(field_map.shape)}"
        )
    chosen = _resolve_backend(backend, image, transfer)
    shape = tuple(image.shape[-spatial:])
    real = _real_for(image.dtype)
    time_map = (
        None
        if transfer.separable
        else _time_map(transfer.timing, shape, device=image.device, dtype=real)
    )

    result = torch.zeros_like(image)
    fused = _fused_accumulate(image)
    spectrum = torch.fft.fftn(image, dim=axes) if chosen == "fft" else None
    working = torch.empty_like(image) if chosen == "fft" else None
    for term in range(transfer.terms):
        if time_map is not None:
            phase = (-2.0 * np.pi * float(transfer.demodulation[term])) * time_map
            torch.mul(spectrum, torch.polar(torch.ones_like(phase), phase), out=working)
            contribution = torch.fft.ifftn(working, dim=axes)
        elif chosen == "fft":
            rate = complex(transfer.rates[term])
            factors = _axis_factors(rate, shape, device=image.device, dtype=real)
            torch.mul(spectrum, factors[0], out=working)
            for factor in factors[1:]:
                working *= factor
            contribution = torch.fft.ifftn(working, dim=axes)
        else:
            from bartorch.tools._correct._triton_spiral import separable_convolve

            contribution = separable_convolve(image, complex(transfer.rates[term]), axes)
        if fused is not None:
            fused(
                result,
                contribution,
                field_map,
                torch.as_tensor(transfer.weights[term], device=image.device, dtype=image.dtype),
                float(transfer.frequencies[0]),
                float(transfer.frequencies[1] - transfer.frequencies[0]),
            )
            continue
        result += _term_weights(transfer, term, field_map) * contribution
        del contribution
    return result


def _time_map(
    timing: ReadoutTiming,
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Readout time, in seconds, at each point of the image's k-space grid, in FFT order.

    Points outside the sampled sphere take the time of its edge.
    """
    squared = torch.zeros(shape, device=device, dtype=torch.float64)
    for axis, length in enumerate(shape):
        coordinate = torch.fft.fftfreq(length, device=device, dtype=torch.float64) * 2.0
        view = [1] * len(shape)
        view[axis] = length
        squared = squared + coordinate.reshape(view) ** 2
    grid = torch.as_tensor(timing.squared_radius, device=device, dtype=torch.float64)
    times = torch.as_tensor(timing.times, device=device, dtype=torch.float64)
    position = squared.clamp(0.0, 1.0) * (len(grid) - 1)
    lower = position.floor().clamp(max=len(grid) - 2).long()
    fraction = position - lower
    interpolated = torch.lerp(times[lower], times[lower + 1], fraction)
    return (interpolated * timing.duration).to(dtype)


def _fused_accumulate(image: torch.Tensor):
    """The Triton weighted accumulator, when the device and dtype allow it."""
    if image.device.type != "cuda" or image.dtype != torch.complex64:
        return None
    try:
        from bartorch.tools._correct._triton_spiral import accumulate_weighted
    except ImportError:
        return None
    return accumulate_weighted


def _resolve_backend(backend: Backend, image: torch.Tensor, transfer: SpiralTransfer) -> str:
    if backend not in ("auto", "fft", "conv"):
        raise ValueError(f"backend must be 'auto', 'fft' or 'conv', not {backend!r}")
    if backend == "conv" and not transfer.separable:
        raise ValueError(
            "backend='conv' needs a separable factorization: fit_transfer(..., method='separable')"
        )
    if backend != "auto":
        return backend
    if image.device.type != "cuda" or not transfer.separable:
        return "fft"
    try:
        import triton  # noqa: F401
    except ImportError:
        return "fft"
    return "conv"
