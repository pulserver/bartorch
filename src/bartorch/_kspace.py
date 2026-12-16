"""K-space preprocessing: apodization windows, band limiting and readout-oversampling removal."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

__all__ = [
    "apodize",
    "band_limit",
    "fermi_window",
    "gaussian_window",
    "hann_window",
    "lowpass",
    "remove_readout_oversampling",
]

#: Default Fermi transition width, in samples of the longest axis: Bernstein et
#: al.'s product setting ``T = 10 / (N / 2)``.
_FERMI_TRANSITION_SAMPLES = 10.0


def _coordinates(shape: tuple[int, ...], device) -> list[torch.Tensor]:
    """Per-axis coordinates, zero at index ``n // 2`` and one at the Nyquist edge.

    Each axis is normalized on its own, so that a radial window over an
    anisotropic grid is an ellipsoid matched to the grid's axes.
    """
    axes = []
    for axis, size in enumerate(shape):
        if size < 1:
            raise ValueError(f"every axis must have at least one sample, got {shape}")
        index = torch.arange(size, device=device, dtype=torch.float64)
        view = [1] * len(shape)
        view[axis] = size
        axes.append(((index - size // 2) / max(size // 2, 1)).reshape(view))
    return axes


def _extend(
    kernel: Callable[[torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    geometry: str,
    device,
) -> torch.Tensor:
    """A one-dimensional kernel over a grid: of the radius, or its product over the axes."""
    coordinates = _coordinates(shape, device)
    if geometry == "radial":
        window = kernel(sum(coordinate**2 for coordinate in coordinates).sqrt())
    elif geometry == "separable":
        window = math.prod(kernel(coordinate.abs()) for coordinate in coordinates)
    else:
        raise ValueError(f"geometry must be radial or separable, got {geometry!r}")
    return torch.broadcast_to(window, shape).to(torch.float32).contiguous()


def fermi_window(
    shape: tuple[int, ...],
    *,
    radius: float = 1.0,
    width: float | None = None,
    geometry: str = "radial",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Fermi apodization window over a centred k-space grid.

    The kernel is

    .. math:: W(u) = \frac{1}{1 + e^{(u - r) / w}},

    with :math:`u` the k-space coordinate normalized per axis to zero at index
    ``n // 2`` and one at the Nyquist edge, :math:`r` the ``radius`` and
    :math:`w` the ``width`` (Bernstein et al. [1]_).

    Parameters
    ----------
    shape : tuple of int
        Grid shape, any number of axes.
    radius : float, default=1.0
        Coordinate of the half-height, as a fraction of the Nyquist edge.  At
        the default a radial window is exactly 0.5 at ``(k_max, 0)``.
    width : float, default=None
        Transition width in the same coordinate.  ``None`` is ten samples of
        the longest axis, ``10 / (max(shape) // 2)``.
    geometry : {"radial", "separable"}, default='radial'
        ``"radial"`` evaluates the kernel on the Euclidean norm of the
        coordinates, an ellipsoid over the grid; ``"separable"`` multiplies the
        kernel along each axis, which retains more of the corners.
    device : torch.device or str, default=None
        Device of the window.

    Returns
    -------
    torch.Tensor
        Real ``float32`` window of shape ``shape``.

    Raises
    ------
    ValueError
        If ``width`` is not positive, ``geometry`` is neither value, or an axis
        is empty.

    References
    ----------
    .. [1] Bernstein MA, Fain SB, Riederer SJ. Effect of windowing and
       zero-filled reconstruction of MRI data on spatial resolution and
       acquisition strategy. J Magn Reson Imaging 2001;14:270-280.

    Examples
    --------
    >>> import bartorch
    >>> window = bartorch.fermi_window((256, 256))
    >>> round(float(window[128, 128]), 3), round(float(window[128, 0]), 3)
    (1.0, 0.5)
    """
    shape = tuple(int(n) for n in shape)
    if width is None:
        width = _FERMI_TRANSITION_SAMPLES / max(max(shape) // 2, 1)
    if width <= 0.0:
        raise ValueError(f"width must be positive, got {width}")

    def kernel(u: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(-(u - radius) / width)

    return _extend(kernel, shape, geometry, device)


def hann_window(
    shape: tuple[int, ...],
    *,
    radius: float = 1.0,
    geometry: str = "radial",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Hann (raised-cosine) apodization window over a centred k-space grid.

    The kernel is :math:`W(u) = \tfrac12 (1 + \cos(\pi u / r))` for
    :math:`u < r` and zero beyond, with :math:`u` normalized as in
    :func:`fermi_window` and :math:`r` the ``radius``.

    Parameters
    ----------
    shape : tuple of int
        Grid shape, any number of axes.
    radius : float, default=1.0
        Coordinate at which the window reaches zero, as a fraction of the
        Nyquist edge.
    geometry : {"radial", "separable"}, default='radial'
        As in :func:`fermi_window`.
    device : torch.device or str, default=None
        Device of the window.

    Returns
    -------
    torch.Tensor
        Real ``float32`` window of shape ``shape``.

    Raises
    ------
    ValueError
        If ``radius`` is not positive, ``geometry`` is neither value, or an
        axis is empty.

    Examples
    --------
    >>> import bartorch
    >>> window = bartorch.hann_window((64, 64))
    >>> round(float(window[32, 32]), 3), round(float(window[32, 0]), 3)
    (1.0, 0.0)
    """
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")

    def kernel(u: torch.Tensor) -> torch.Tensor:
        scaled = u / radius
        taper = 0.5 * (1.0 + torch.cos(math.pi * scaled.clamp(max=1.0)))
        return taper * (scaled < 1.0)

    return _extend(kernel, tuple(int(n) for n in shape), geometry, device)


def gaussian_window(
    shape: tuple[int, ...],
    *,
    sigma: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Gaussian window over a centred k-space grid, its width in samples.

    :math:`W(k) = \exp(-|k|^2 / (2 \sigma^2))`, with :math:`k` the offset
    from index ``n // 2`` in samples along every axis, so the window is round
    in samples whatever the grid's aspect.

    Parameters
    ----------
    shape : tuple of int
        Grid shape, any number of axes.
    sigma : float
        Standard deviation, in samples.
    device : torch.device or str, default=None
        Device of the window.

    Returns
    -------
    torch.Tensor
        Real ``float32`` window of shape ``shape``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive.

    Examples
    --------
    >>> import bartorch
    >>> window = bartorch.gaussian_window((64,), sigma=8.0)
    >>> window.shape, round(float(window[32]), 3)
    (torch.Size([64]), 1.0)
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    square = torch.zeros((), dtype=torch.float64, device=device)
    for axis, size in enumerate(shape):
        offset = torch.arange(int(size), dtype=torch.float64, device=device) - int(size) // 2
        view = [1] * len(shape)
        view[axis] = int(size)
        square = square + offset.reshape(view) ** 2
    window = torch.exp(-square / (2.0 * float(sigma) ** 2))
    return torch.broadcast_to(window, tuple(int(n) for n in shape)).to(torch.float32).contiguous()


def apodize(
    kspace: torch.Tensor,
    *,
    kind: str = "fermi",
    axes: tuple[int, ...] = (-2, -1),
    **kwargs,
) -> torch.Tensor:
    """Multiply centred k-space by an apodization window over ``axes``.

    The window is built over ``axes`` and broadcast along the other axes, so
    every coil, frame or slice is weighted identically.

    Parameters
    ----------
    kspace : torch.Tensor
        Centred k-space: the zero frequency at index ``n // 2`` along ``axes``.
    kind : {"fermi", "hann", "gaussian"}, default='fermi'
        :func:`fermi_window`, :func:`hann_window` or :func:`gaussian_window`.
    axes : tuple of int, default=(-2, -1)
        Axes spanning the k-space grid.
    **kwargs
        Passed to the window: ``radius``, ``width`` and ``geometry`` for
        ``"fermi"``, ``radius`` and ``geometry`` for ``"hann"``, ``sigma``
        for ``"gaussian"``.

    Returns
    -------
    torch.Tensor
        The apodized k-space, on the device of ``kspace``.

    Raises
    ------
    ValueError
        If ``kind`` is neither value.

    Examples
    --------
    >>> import bartorch
    >>> kspace = bartorch.tools.phantom(32, kspace=True)
    >>> bartorch.apodize(kspace, kind="hann").shape
    torch.Size([32, 32])
    """
    builders = {"fermi": fermi_window, "hann": hann_window, "gaussian": gaussian_window}
    if kind not in builders:
        raise ValueError(f"kind must be fermi, hann or gaussian, got {kind!r}")
    kspace = torch.as_tensor(kspace)
    axes = tuple(axis % kspace.ndim for axis in axes)
    shape = tuple(kspace.shape[axis] for axis in axes)
    window = builders[kind](shape, device=kspace.device, **kwargs)
    view = [1] * kspace.ndim
    for axis, size in zip(axes, shape, strict=True):
        view[axis] = size
    real = kspace.real.dtype if kspace.is_complex() else kspace.dtype
    if not real.is_floating_point:
        real = torch.float32
    return kspace * window.to(real).reshape(view)


def lowpass(
    image: torch.Tensor,
    *,
    kind: str = "fermi",
    axes: tuple[int, ...] = (-2, -1),
    **kwargs,
) -> torch.Tensor:
    """Low-pass an image by apodizing its k-space over ``axes``.

    The image is taken to k-space by the centred unitary transform over
    ``axes`` (:func:`bartorch.fft`), multiplied by the window
    (:func:`apodize`) and transformed back, so a window of ones returns the
    image unchanged.

    Parameters
    ----------
    image : torch.Tensor
        Complex or real image, its origin at index ``n // 2`` along ``axes``.
    kind : {"fermi", "hann", "gaussian"}, default='fermi'
        The window, as :func:`apodize` takes it.
    axes : tuple of int, default=(-2, -1)
        Axes Fourier encoded together.
    **kwargs
        Passed to the window.

    Returns
    -------
    torch.Tensor
        Complex64, the shape of ``image``, on its device.

    Examples
    --------
    >>> import bartorch
    >>> image = bartorch.tools.phantom(32)
    >>> smooth = bartorch.lowpass(image, kind="gaussian", sigma=4.0)
    >>> smooth.shape
    torch.Size([32, 32])
    """
    from bartorch._fourier import fft

    image = torch.as_tensor(image).to(torch.complex64)
    axes = tuple(axis % image.ndim for axis in axes)
    kspace = apodize(fft(image, axes, unitary=True), kind=kind, axes=axes, **kwargs)
    return fft(kspace, axes, inverse=True, unitary=True)


def band_limit(image: torch.Tensor, keep: tuple[int, ...], axes: tuple[int, ...]) -> torch.Tensor:
    """Keep the central ``keep`` k-space samples of ``image`` over ``axes``, on the same grid.

    The image a scan sampling only the central ``keep`` lines would give,
    zero-filled back to the grid of ``image``: the resolution of a coarser
    voxel, ``n / keep`` times the voxel along each axis, without resampling.
    Centred unitary FFT; the zero frequency stays at index ``n // 2``.

    Parameters
    ----------
    image : torch.Tensor
        Complex or real image.
    keep : tuple of int
        Samples kept along each of ``axes``; the full size leaves that axis
        unchanged.
    axes : tuple of int
        Image axes, one per entry of ``keep``.

    Returns
    -------
    torch.Tensor
        Complex, the shape and device of ``image``.

    Raises
    ------
    ValueError
        If ``keep`` and ``axes`` differ in length, or an entry of ``keep`` is
        below one or above its axis's size.

    Examples
    --------
    >>> import bartorch
    >>> image = bartorch.tools.phantom(32)
    >>> bartorch.band_limit(image, (16, 16), (-2, -1)).shape
    torch.Size([32, 32])
    """
    from bartorch._fourier import fft
    from bartorch._util import resize

    image = torch.as_tensor(image)
    keep, axes = tuple(int(k) for k in keep), tuple(a % image.ndim for a in axes)
    if len(keep) != len(axes):
        raise ValueError(f"keep {keep} does not have one size per axis of {axes}")
    if any(not 1 <= k <= image.shape[a] for k, a in zip(keep, axes, strict=True)):
        raise ValueError(f"keep {keep} is not within the sizes of axes {axes}")
    if not image.is_complex():
        image = image.to(torch.complex64)
    shape = tuple(image.shape)
    cropped = list(shape)
    for k, a in zip(keep, axes, strict=True):
        cropped[a] = k
    if tuple(cropped) == shape:
        return image
    kspace = resize(resize(fft(image, axes=axes, unitary=True), tuple(cropped)), shape)
    return fft(kspace, axes=axes, unitary=True, inverse=True)


def remove_readout_oversampling(
    kspace: torch.Tensor, target_size: int, *, axis: int = -1
) -> torch.Tensor:
    """Crop the readout's field of view to ``target_size`` samples, in the image domain.

    The readout is transformed to the image domain with the centred unitary
    transform (:func:`bartorch.fft`), cropped symmetrically about index
    ``n // 2`` and transformed back: the result is k-space over the same
    extent, sampled ``n / target_size`` times more coarsely.

    Parameters
    ----------
    kspace : torch.Tensor
        Centred k-space with the readout along ``axis``.
    target_size : int
        Number of readout samples to keep, the reconstructed matrix size.
    axis : int, default=-1
        Readout axis.

    Returns
    -------
    torch.Tensor
        Complex64 k-space with ``target_size`` samples along ``axis``, or ``kspace``
        itself when it already has ``target_size``.

    Raises
    ------
    ValueError
        If ``target_size`` is not in ``[1, n]``.

    Examples
    --------
    >>> import bartorch
    >>> kspace = bartorch.tools.phantom(64, kspace=True)
    >>> bartorch.remove_readout_oversampling(kspace, 32).shape
    torch.Size([64, 32])
    """
    from bartorch._fourier import fft
    from bartorch._util import resize

    kspace = torch.as_tensor(kspace)
    current = kspace.shape[axis]
    if not 0 < target_size <= current:
        raise ValueError(f"target_size must be in [1, {current}], got {target_size}")
    if target_size == current:
        return kspace
    image = fft(kspace, axis, inverse=True, unitary=True)
    shape = list(image.shape)
    shape[axis] = target_size
    return fft(resize(image, tuple(shape)), axis, unitary=True).reshape(shape)
