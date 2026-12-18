"""EPI readout corrections: ramp-sampling resampling and odd/even phase."""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = [
    "correct_lines",
    "epi_ramp_operator",
    "estimate_epi_echo_phase",
    "estimate_epi_phase",
]


def _hybrid(rows: torch.Tensor, *, inverse: bool = True) -> torch.Tensor:
    """Centred unitary transform along the readout (the last axis), as in :func:`bartorch.fft`.

    These transforms run on a few lines at a time, once per readout as the
    readouts stream in. Lines on the host are transformed by NumPy in the
    calling thread: a BART call costs more than the transform of a line, and
    ``torch.fft`` wakes torch's thread pool, which then competes for the cores
    with the reconstruction's own threads.
    """
    rows = torch.as_tensor(rows)
    if not rows.is_complex():
        rows = rows.to(torch.complex64)
    if rows.device.type == "cpu":
        transform = np.fft.ifft if inverse else np.fft.fft
        centred = np.fft.ifftshift(rows.resolve_conj().numpy(), axes=-1)
        out = np.fft.fftshift(transform(centred, axis=-1, norm="ortho"), axes=-1)
        return torch.from_numpy(out.astype(rows.numpy().dtype, copy=False))
    return _device_hybrid(rows, inverse=inverse)


def _device_hybrid(rows: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    transform = torch.fft.ifft if inverse else torch.fft.fft
    centred = torch.fft.ifftshift(rows, dim=-1)
    return torch.fft.fftshift(transform(centred, dim=-1, norm="ortho"), dim=-1)


def _unwrap(phase: torch.Tensor) -> torch.Tensor:
    """``phase`` unwrapped along its last axis, by the rule of :func:`bartorch.unwrap`."""
    jumps = torch.diff(phase, dim=-1)
    steps = -torch.sign(jumps) * torch.ceil(jumps.abs() / math.pi) * math.pi
    steps = torch.where(jumps.abs() > math.pi, steps, torch.zeros_like(steps))
    return torch.cat([phase[..., :1], phase[..., 1:] + torch.cumsum(steps, dim=-1)], dim=-1)


def _readout_coordinate(size: int, device) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, size, dtype=torch.float64, device=device)


def _polyval(coordinate: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    total = torch.zeros_like(coordinate)
    for power in range(coefficients.shape[0] - 1, -1, -1):
        total = total * coordinate + coefficients[power]
    return total


def _delayed(k: torch.Tensor, samples: float) -> torch.Tensor:
    if samples == 0.0 or k.shape[0] < 2:
        return k
    index = torch.arange(k.shape[0], dtype=torch.float64, device=k.device) - samples
    below = torch.clamp(torch.floor(index), 0, k.shape[0] - 2).to(torch.long)
    fraction = index - below
    return k[below] + (k[below + 1] - k[below]) * fraction


def epi_ramp_operator(
    sample_positions: torch.Tensor,
    target_positions: torch.Tensor,
    support: int,
    *,
    delay: float = 0.0,
    regularization: float = 1e-6,
) -> torch.Tensor:
    r"""Band-limited resampling of a readout from its sampled to its target positions.

    The readout model assumes an object spanning ``support`` image pixels with
    :math:`s(k) = \sum_x e^{-2\pi i k x} o_x` over
    :math:`x = -\lfloor S/2 \rfloor, \dots, S - 1 - \lfloor S/2 \rfloor`.  The
    operator is :math:`E_t (E_s^H E_s + \lambda n I)^{-1} E_s^H`, the
    regularized least-squares fit of the object to the ``n`` samples followed
    by the transform at the targets.  In the absence of regularization,
    resampling is exact in this finite-dimensional signal model when the
    acquired samples uniquely determine the object. Tikhonov regularization
    improves conditioning at the expense of bias; it cannot recover information
    missing from the acquisition.

    Parameters
    ----------
    sample_positions : torch.Tensor
        k-space position of each sample, in cycles per pixel of the
        reconstructed matrix, within :math:`[-1/2, 1/2]`: the readout's
        trajectory under the ADC, ramps included.
    target_positions : torch.Tensor
        Positions of the uniform grid, in the same units.
    support : int
        Pixels the object spans along the readout: the reconstructed matrix
        size.
    delay : float, default=0.0
        Gradient delay in sample intervals: sample ``i`` is taken where the
        trajectory is at ``i - delay``.
    regularization : float, default=1e-06
        Tikhonov weight :math:`\lambda`, relative to the sample count.

    Returns
    -------
    torch.Tensor
        Complex64 operator ``(targets, samples)`` on the device of
        ``sample_positions``; a ``(coils, samples)`` readout is resampled as
        ``readout @ operator.T``.

    Raises
    ------
    ValueError
        If either position set has fewer than two entries, or ``support`` is
        not positive.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> sampled = torch.sin(torch.linspace(-1.4, 1.4, 96)) * 0.5
    >>> uniform = torch.arange(-32.0, 32.0) / 64
    >>> epi_ramp_operator(sampled, uniform, 64).shape
    torch.Size([64, 96])
    """
    sample_positions = torch.as_tensor(sample_positions)
    device = sample_positions.device
    taken_at = _delayed(sample_positions.reshape(-1).to(torch.float64), float(delay))
    wanted_at = torch.as_tensor(target_positions, device=device).reshape(-1).to(torch.float64)
    support = int(support)
    if taken_at.shape[0] < 2 or wanted_at.shape[0] < 2:
        raise ValueError("both position sets must describe a readout")
    if support < 1:
        raise ValueError(f"support must be positive, got {support}")

    grid = torch.arange(support, dtype=torch.float64, device=device) - support // 2
    taken = torch.exp(-2j * math.pi * torch.outer(taken_at, grid))
    wanted = torch.exp(-2j * math.pi * torch.outer(wanted_at, grid))
    identity = torch.eye(support, dtype=torch.complex128, device=device)
    normal = taken.conj().T @ taken + regularization * taken_at.shape[0] * identity
    return (wanted @ torch.linalg.solve(normal, taken.conj().T)).to(torch.complex64)


def estimate_epi_phase(
    navigator_lines: list[torch.Tensor],
    *,
    polynomial_order: int = 1,
) -> torch.Tensor:
    r"""Estimate odd–even EPI readout phase differences from a three-line navigator.

    The navigator is three blip-nulled readouts of alternating polarity.  In
    hybrid space (the centred inverse transform along the readout), the phase
    of :math:`\sum_c m_c b_c^*`, with :math:`m` the mean of the two forward
    lines and :math:`b` the reversed line, is unwrapped and fitted with a
    polynomial by least squares weighted by the modulus of that sum, ignoring
    samples below a tenth of its peak.

    Parameters
    ----------
    navigator_lines : list of torch.Tensor
        Three ``(coils, samples)`` lines of polarity ``+ - +``, the reversed
        line already flipped into forward readout order.
    polynomial_order : int, default=1
        Polynomial order; one is a constant and a linear term, the phase of a
        constant offset and a gradient or ADC delay.

    Returns
    -------
    torch.Tensor
        Float64 polynomial coefficients, lowest order first, of the correction
        :func:`correct_lines` applies to a reversed line.

    Raises
    ------
    ValueError
        If fewer than three lines are given, or the order is negative.

    Notes
    -----
    The returned coefficients are the correction :func:`correct_lines` applies to a
    reversed line: the negative of the phase that line carries. The constant is
    defined modulo :math:`2\pi`.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> line = torch.exp(-torch.linspace(-3, 3, 64) ** 2).to(torch.complex64)[None]
    >>> estimate_epi_phase([line, line.flip(-1), line]).shape
    torch.Size([2])
    """
    if len(navigator_lines) < 3:
        raise ValueError(
            f"the navigator is three lines of alternating polarity, got {len(navigator_lines)}"
        )
    if polynomial_order < 0:
        raise ValueError("polynomial_order must be non-negative")

    forward = 0.5 * (_hybrid(navigator_lines[0]) + _hybrid(navigator_lines[2]))
    return _fit_odd_even(forward, _hybrid(navigator_lines[1]), polynomial_order)


def _fit_odd_even(forward: torch.Tensor, backward: torch.Tensor, order: int) -> torch.Tensor:
    """Weighted polynomial fit of the phase of ``forward * conj(backward)``, in hybrid space."""
    cross = (forward * backward.conj()).sum(0)
    weights = cross.abs().to(torch.float64)
    phase = _unwrap(torch.angle(cross).to(torch.float64))
    coordinate = _readout_coordinate(phase.shape[0], phase.device)
    keep = weights > 0.1 * weights.max()
    design = torch.stack([coordinate[keep] ** p for p in range(order + 1)], dim=-1)
    scaled = design * weights[keep, None]
    return torch.linalg.lstsq(scaled, (phase[keep] * weights[keep])[:, None]).solution[:, 0]


def estimate_epi_echo_phase(
    reference_lines: list[torch.Tensor],
    reversed_lines: list[bool],
    *,
    polynomial_order: int = 1,
) -> torch.Tensor:
    r"""Estimate echo-dependent odd–even EPI phase differences from a blip-free reference.

    The reference train uses the imaging readout gradient and echo timing, with
    the phase-encoding blips disabled. The phase difference between each
    reversed echo and the average of its neighbouring forward echoes is
    estimated as in :func:`estimate_epi_phase`. Averaging the neighbouring
    echoes approximates the forward-polarity signal at the reversed echo's time
    when phase changes are small and locally linear in time. At either end of
    the train, a reversed echo uses the nearest two-sided estimate, or a
    one-sided estimate if no reversed echo has two neighbours. Forward echoes
    are not corrected.

    Parameters
    ----------
    reference_lines : list of torch.Tensor
        The reference train's ``(coils, samples)`` lines in echo order,
        reversed lines already flipped into forward readout order.
    reversed_lines : list of bool
        Whether each echo was read with the negative read gradient.
    polynomial_order : int, default=1
        Polynomial order; one is a constant and a linear term.

    Returns
    -------
    torch.Tensor
        Float64 ``(echoes, polynomial_order + 1)`` coefficients, one row per
        echo, as :func:`estimate_epi_phase`.

    Raises
    ------
    ValueError
        If the two lists differ in length, the train has no forward echo next
        to a reversed one, or the order is negative.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> line = torch.exp(-torch.linspace(-3, 3, 64) ** 2).to(torch.complex64)[None]
    >>> estimate_epi_echo_phase([line, line.flip(-1), line], [False, True, False]).shape
    torch.Size([3, 2])
    """
    if len(reference_lines) != len(reversed_lines):
        raise ValueError(
            f"{len(reference_lines)} reference lines but {len(reversed_lines)} polarities"
        )
    if polynomial_order < 0:
        raise ValueError("polynomial_order must be non-negative")
    count = len(reference_lines)
    flags = [bool(flag) for flag in reversed_lines]
    hybrid = [_hybrid(line) for line in reference_lines]
    device = hybrid[0].device if hybrid else None
    coefficients = torch.zeros(count, polynomial_order + 1, dtype=torch.float64, device=device)

    interior, edges = [], []
    for echo in range(count):
        if not flags[echo]:
            continue
        sides = [j for j in (echo - 1, echo + 1) if 0 <= j < count and not flags[j]]
        if not sides:
            continue
        forward = sum(hybrid[j] for j in sides) / len(sides)
        fit = _fit_odd_even(forward, hybrid[echo], polynomial_order)
        coefficients[echo] = fit
        (interior if len(sides) == 2 else edges).append(echo)
    if not interior and not edges:
        raise ValueError("the reference train has no forward echo next to a reversed one")
    if interior:
        for echo in edges:
            nearest = min(interior, key=lambda other: abs(other - echo))
            coefficients[echo] = coefficients[nearest]
    return coefficients


def correct_lines(
    lines: list[tuple[torch.Tensor, bool]], phase: torch.Tensor | None = None
) -> list[torch.Tensor]:
    """Reorder reversed EPI readouts and correct their odd–even phase differences.

    A reversed line is flipped along the readout and, in hybrid space,
    multiplied by :math:`e^{i p(u)}`, the polynomial ``phase`` over
    :math:`u \\in [-1, 1]`.  Forward lines define the grid and pass unchanged.

    Parameters
    ----------
    lines : list of tuple
        ``(data, reversed)`` per line, ``data`` of shape ``(coils, samples)``.
    phase : torch.Tensor, default=None
        Coefficients from :func:`estimate_epi_phase`.  ``None`` flips reversed
        lines without phase correction.

    Returns
    -------
    list of torch.Tensor
        Complex64 lines in forward readout order, each on its input's device.

    Examples
    --------
    >>> import torch
    >>> from bartorch import tools
    >>> line = torch.exp(-torch.linspace(-3, 3, 64) ** 2).to(torch.complex64)[None]
    >>> phase = estimate_epi_phase([line, line.flip(-1), line])
    >>> [x.shape for x in correct_lines([(line.flip(-1), True)], phase)]
    [torch.Size([1, 64])]
    """
    rows = [torch.as_tensor(data) for data, _ in lines]
    corrected = [row.to(torch.complex64) for row in rows]
    groups = {}
    for index, (row, (_, backwards)) in enumerate(zip(rows, lines, strict=True)):
        if backwards:
            groups.setdefault((tuple(row.shape), row.device), []).append(index)
    for (shape, device), indices in groups.items():
        batch = torch.flip(torch.stack([corrected[i] for i in indices]), [-1])
        if phase is not None:
            coefficients = torch.as_tensor(phase, device=device).to(torch.float64)
            ramp = _polyval(_readout_coordinate(shape[-1], device), coefficients)
            rotation = torch.polar(torch.ones_like(ramp), ramp).to(torch.complex64)
            batch = _hybrid(_hybrid(batch) * rotation, inverse=False)
        for i, row in zip(indices, batch, strict=True):
            corrected[i] = row
    return corrected


class EpiPhaseCorrection:
    """Odd/even phase correction fitted from a navigator or echo train.

    Forward lines retain their readout order. Reversed lines are flipped
    and corrected by the fitted polynomial in hybrid space.

    Parameters
    ----------
    reference_lines : sequence of tensor
        Navigator or echo-train readouts.
    reference_kind : str, default='navigator'
        Fit navigator or echo-train data.
    reversed_lines : sequence of bool, default=None
        Readout polarities for an echo train.
    polynomial_order : int, default=1
        Hybrid-space phase polynomial order.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import EpiPhaseCorrection
    >>> line = torch.exp(-torch.linspace(-3, 3, 64)**2).to(torch.complex64)[None]
    >>> correction = EpiPhaseCorrection([line, line.flip(-1), line])
    >>> correction(line, reversed=True).shape
    torch.Size([1, 64])
    """

    def __init__(
        self,
        reference_lines,
        *,
        reference_kind="navigator",
        reversed_lines=None,
        polynomial_order=1,
    ):
        if reference_kind == "navigator":
            self.coefficients = estimate_epi_phase(
                reference_lines, polynomial_order=polynomial_order
            )
        elif reference_kind == "echo_train":
            if reversed_lines is None:
                raise ValueError("echo-train correction requires the readout polarities")
            self.coefficients = estimate_epi_echo_phase(
                reference_lines, reversed_lines, polynomial_order=polynomial_order
            )
        else:
            raise ValueError("reference_kind must be navigator or echo_train")
        self._matrices = {}

    @classmethod
    def from_coefficients(cls, coefficients=None):
        """Restore fitted polynomial coefficients, or flip without phase correction.

        Parameters
        ----------
        coefficients : array_like or None, default=None
            Fitted polynomial coefficients, or no phase correction.

        Returns
        -------
        EpiPhaseCorrection
            Restored correction.
        """
        obj = cls.__new__(cls)
        obj.coefficients = None if coefficients is None else torch.as_tensor(coefficients).clone()
        obj._matrices = {}
        return obj

    def _phase(self, echo):
        if self.coefficients is not None and self.coefficients.ndim == 2:
            if echo is None:
                raise ValueError("echo index is required for echo-dependent coefficients")
            return self.coefficients[echo]
        return self.coefficients

    def __call__(self, line, *, reversed=False, echo=None):
        """Correct a single readout on its input device."""
        if not reversed:
            return torch.as_tensor(line).to(torch.complex64)
        return correct_lines([(torch.as_tensor(line), True)], self._phase(echo))[0]

    def matrix(self, samples, *, reversed=True, echo=None, device=None):
        """Return the right-multiplication matrix (samples, samples).

        Parameters
        ----------
        samples : int
            Number of readout samples.
        reversed : bool, default=True
            Whether to reverse the readout.
        echo : int or None, default=None
            Echo index for echo-dependent coefficients.
        device : torch.device or str, default=None
            Matrix device, CPU if unspecified.

        Returns
        -------
        torch.Tensor
            Right-multiplication matrix.
        """
        device = torch.device(device or "cpu")
        key = (samples, bool(reversed), echo, device)
        if key not in self._matrices:
            if len(self._matrices) >= 16:
                self._matrices.clear()
            identity = torch.eye(samples, dtype=torch.complex64, device=device)
            self._matrices[key] = self(identity, reversed=reversed, echo=echo)
        return self._matrices[key]
