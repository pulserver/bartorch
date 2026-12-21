"""The wave point-spread function from a phase-encode trajectory, and its calibration."""

from __future__ import annotations

import math

import numpy as np
import torch

from bartorch.linop._mri import _per_axis

__all__ = ["WaveCalibration"]


def _trajectory(trajectory) -> np.ndarray:
    k = np.asarray(
        trajectory.detach().cpu() if isinstance(trajectory, torch.Tensor) else trajectory,
        dtype=np.float64,
    )
    if k.ndim == 1:
        k = k[:, None]
    if k.ndim != 2:
        raise ValueError(f"a trajectory is (readout, encodes), not {k.shape}")
    return k


def _played(k: np.ndarray, scale, delay) -> np.ndarray:
    """``scale * k(t - delay)`` per axis, with ``t`` and ``delay`` in readout samples.

    The delay is a linear phase on the spectrum of each axis's trajectory, so
    the trajectory is taken as periodic over the readout.
    """
    n = k.shape[0]
    spectrum = np.fft.rfft(k, axis=0)
    ramp = np.exp(-2j * math.pi * np.fft.rfftfreq(n)[:, None] * np.asarray(delay)[None, :])
    return np.asarray(scale)[None, :] * np.fft.irfft(spectrum * ramp, n, axis=0)


def _locations(n: int, fov: float) -> np.ndarray:
    """Voxel positions in metres, voxel ``n // 2`` at the centre."""
    return fov / n * (np.arange(n) - n // 2)


def wave_psf(
    trajectory,
    image_shape,
    fov,
    *,
    scale: float | tuple[float, ...] = 1.0,
    delay: float | tuple[float, ...] = 0.0,
    centred: bool = True,
) -> torch.Tensor:
    r"""Wave point-spread function from the wave's phase-encode trajectory.

    .. math::

        \mathrm{psf}[r, t] = \exp\left(-2\pi i \sum_a s_a k_a(t - d_a) \, r_a\right)

    over voxel positions :math:`r` along the phase encodes and readout samples
    :math:`t`, in the layout :func:`~bartorch.linop.WaveSense` takes as
    ``psf``.  Any waveform is accepted, for instance a tapered wave.

    Parameters
    ----------
    trajectory : array_like
        Wave k-space coordinates in cycles/m, ``(readout, encodes)``, one row
        per ADC sample.
    image_shape : tuple of int
        Spatial image shape ``([z,] y, x)`` before readout oversampling.
    fov : float or tuple of float
        Field of view along the phase encodes in m, one value or ``(z, y)``.
        Voxel ``n // 2`` is at the centre.
    scale : float or tuple of float, default=1.0
        Gradient amplitude relative to nominal, one value or ``(z, y)``.
    delay : float or tuple of float, default=0.0
        Delay of each wave relative to the ADC in readout samples, one value
        or ``(z, y)``.  Applied as a linear phase on the trajectory's
        spectrum, so the trajectory is taken as periodic over the readout.
    centred : bool, default=True
        Readout in acquisition order, for ``WaveSense(centred=True)``.  False
        applies ``ifftshift`` along the readout, for BART's uncentred
        transform.

    Returns
    -------
    tensor, shape ([z,] y, readout)
        The point spread function, complex128.

    Raises
    ------
    ValueError
        When the trajectory's axes do not match the phase encodes, or the
        readout is shorter than ``x``.

    Notes
    -----
    ``trajectory``: ``readout`` is the oversampled readout length.

    Examples
    --------
    >>> import math, torch
    >>> from bartorch.linop import _wave as linop
    >>> t = torch.arange(48) / 48
    >>> trajectory = (60.0 * torch.sin(2 * math.pi * 3 * t))[:, None]     # ky in cycles/m
    >>> linop.wave_psf(trajectory, (16, 16), 0.2).shape
    torch.Size([16, 48])
    """
    k = _trajectory(trajectory)
    image_shape = tuple(int(n) for n in image_shape)
    encodes = image_shape[:-1]
    readout, axes = k.shape
    if axes != len(encodes):
        raise ValueError(f"a trajectory of {axes} axes for {len(encodes)} phase encodes")
    if readout < image_shape[-1]:
        raise ValueError(f"a readout of {readout} is shorter than the image's {image_shape[-1]}")
    fovs = _per_axis(fov, axes, "fov")
    k = _played(k, _per_axis(scale, axes, "scale"), _per_axis(delay, axes, "delay"))

    phase = np.zeros((*encodes, readout))
    for axis, (n, length) in enumerate(zip(encodes, fovs)):
        shape = [1] * axes + [readout]
        shape[axis] = n
        phase = phase + (_locations(n, length)[:, None] * k[None, :, axis]).reshape(shape)
    psf = np.exp(-2j * math.pi * phase)
    if not centred:
        psf = np.fft.ifftshift(psf, axes=-1)
    return torch.from_numpy(psf)


def _kernel(lines_out, lines_in, shift, n) -> np.ndarray:
    """``(out, in, readout)``: the wave's point-spread function as a k-space convolution.

    Multiplying a centred unitary DFT of ``n`` points by ``exp(-2 pi i s p / n)``
    over ``p = -n // 2 ...`` moves line ``l`` into line ``j`` with weight
    ``(1/n) sum_p exp(-2 pi i (j - l + s) p / n)``, the Dirichlet kernel below.
    """
    u = lines_out[:, None, None] - lines_in[None, :, None] + shift[None, None, :]
    a = -(n // 2)
    return np.exp(-1j * math.pi * u * (2 * a + n - 1) / n) * np.sinc(u) / np.sinc(u / n)


def _along(mask: np.ndarray, axis: int) -> np.ndarray:
    return np.any(mask, axis=tuple(b for b in range(mask.ndim) if b != axis))


def _support(lines: np.ndarray) -> slice:
    where = np.flatnonzero(lines)
    return slice(int(where[0]), int(where[-1]) + 1)


def wave_calibrate(
    reference,
    wave,
    trajectory,
    fov,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Fit the wave's gradient amplitude and delay to a wave-free calibration region.

    The model predicts the wave-encoded samples from the reference: inverse
    FFT along the phase encodes, multiplication by :func:`wave_psf`, and FFT
    back.  Per phase-encode axis, scale and delay are fitted by nonlinear
    least squares (``scipy.optimize.least_squares``) starting from 1 and 0.
    The residual is taken on the acquired wave lines whose neighbourhood,
    within the wave's largest excursion in lines, lies inside the calibration
    region; k-space outside the region is neglected.

    Parameters
    ----------
    reference : array_like
        Wave-free k-space ``(coils, [kz,] ky, readout)``, zero outside the
        calibration region, with the readout in acquisition order.
    wave : array_like
        Wave-encoded k-space on the same grid, zero where not acquired.
    trajectory : array_like
        Nominal wave trajectory, as for :func:`wave_psf`.
    fov : float or tuple of float
        Field of view along the phase encodes in m, one value or ``(z, y)``.

    Returns
    -------
    scale, delay : tuple of float
        One per phase encode, ``(z, y)`` in 3D: the gradient amplitude
        relative to nominal and the delay in readout samples, as
        :func:`wave_psf` takes them.

    Raises
    ------
    ValueError
        When the shapes disagree, or no acquired line has its neighbourhood
        inside the calibration region.

    Examples
    --------
    >>> import math, torch, bartorch
    >>> from bartorch.linop import _wave as linop
    >>> from bartorch import tools
    >>> t = torch.arange(48) / 48
    >>> trajectory = (10.0 * torch.sin(2 * math.pi * 3 * t))[:, None]
    >>> psf = linop.wave_psf(trajectory, (16, 16), 0.2, scale=1.1).to(torch.complex64)
    >>> image = bartorch.resize(tools.phantom(16, coils=2)[:, 0], (2, 16, 48))
    >>> reference = bartorch.fft(image, (-2, -1), unitary=True)
    >>> hybrid = bartorch.ifft(reference, -2, unitary=True)          # y, readout
    >>> wave = bartorch.fft(hybrid * psf, -2, unitary=True)
    >>> scale, delay = linop.wave_calibrate(reference, wave, trajectory, 0.2)
    >>> round(scale[0], 2)
    1.1
    """
    from scipy.ndimage import binary_erosion
    from scipy.optimize import least_squares

    def array(x):
        x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        return x.astype(np.complex128)

    ref, data = array(reference), array(wave)
    k = _trajectory(trajectory)
    if ref.shape != data.shape:
        raise ValueError(f"reference {ref.shape} and wave {data.shape} differ")
    axes = ref.ndim - 2
    if k.shape != (ref.shape[-1], axes):
        raise ValueError(f"a trajectory of {k.shape} for {axes} phase encodes of {ref.shape[-1]}")
    grid = ref.shape[1:-1]
    fovs = _per_axis(fov, axes, "fov")

    region = np.any(ref != 0, axis=(0, -1))
    margin = [int(math.ceil(np.abs(k[:, a]).max() * fovs[a])) for a in range(axes)]
    inner = binary_erosion(region, np.ones([2 * m + 1 for m in margin], bool), border_value=0)
    fitted = inner & np.any(data != 0, axis=(0, -1))
    if not fitted.any():
        raise ValueError(f"no acquired line lies {margin} lines inside the calibration region")

    # Only the calibration region's lines feed the model and only its inner lines are compared.
    lines_in = [_support(_along(region, a)) for a in range(axes)]
    lines_out = [_support(_along(fitted, a)) for a in range(axes)]
    source = ref[(slice(None), *lines_in)]
    keep = fitted[tuple(lines_out)]
    target = data[(slice(None), *lines_out)][:, keep]
    norm = np.linalg.norm(target)

    def residual(p):
        played = _played(k, p[:axes], p[axes:])
        model = source
        for a in range(axes):
            K = _kernel(
                np.arange(grid[a])[lines_out[a]],
                np.arange(grid[a])[lines_in[a]],
                played[:, a] * fovs[a],
                grid[a],
            )
            moved = np.einsum("jit,...it->...jt", K, np.moveaxis(model, 1 + a, -2))
            model = np.moveaxis(moved, -2, 1 + a)
        r = (model[:, keep] - target).ravel() / norm
        return np.concatenate([r.real, r.imag])

    fit = least_squares(residual, np.r_[np.ones(axes), np.zeros(axes)])
    return tuple(float(v) for v in fit.x[:axes]), tuple(float(v) for v in fit.x[axes:])


class WaveCalibration:
    """Wave-CAIPI PSF from paired references, a trajectory or a Shuffling coefficient.

    Parameters
    ----------
    reference, wave : array_like
        Wave-free and wave-encoded calibration k-space (coils, [z,] y, readout).
    trajectory : array_like
        Nominal wave trajectory ``(readout, encodes)`` in cycles/m, sampled
        at the ADC dwell times. Columns follow the phase-encoding axis order
        (y in 2D; z, y in 3D).
    image_shape : tuple
        Spatial image shape ``([z,] y, x)`` before readout oversampling.
    fov : float or tuple
        Phase-encoding fields of view in metres, a scalar or (z, y) in 3D.
    centred : bool, default=True
        True uses acquisition-order samples for a centred WaveSense transform.
        False applies an inverse FFT shift along the readout.

    Attributes
    ----------
    scale, delay : tuple or torch.Tensor
        Fitted gradient amplitude factors and delays in samples.
    psf : torch.Tensor
        Complex wave PSF of shape ``([z,] y, readout)``; readout is
        the oversampled ADC length.

    Examples
    --------
    >>> import torch
    >>> from bartorch.linop import WaveCalibration
    >>> trajectory = torch.zeros(48, 1)
    >>> model = WaveCalibration.from_trajectory(trajectory, (16, 16), 0.2)
    >>> model.psf.shape
    torch.Size([16, 48])
    """

    def __init__(self, reference, wave, trajectory, image_shape, fov, *, centred=True):
        self.image_shape = tuple(int(n) for n in image_shape)
        self.centred = bool(centred)
        self.scale, self.delay = wave_calibrate(reference, wave, trajectory, fov)
        self.psf = wave_psf(
            trajectory,
            self.image_shape,
            fov,
            scale=self.scale,
            delay=self.delay,
            centred=self.centred,
        )

    @classmethod
    def from_trajectory(
        cls,
        trajectory,
        image_shape,
        fov,
        *,
        scale=1.0,
        delay=0.0,
        centred=True,
        dtype=None,
    ):
        """Construct from an externally calibrated or prescribed trajectory.

        Parameters
        ----------
        trajectory : array_like
            Wave trajectory ``(readout, encodes)`` in cycles/m, with columns
            in phase-encoding axis order (y in 2D; z, y in 3D).
        image_shape : tuple
            Spatial image shape ``([z,] y, x)`` before readout oversampling.
        fov : float or tuple
            Phase-encoding fields of view in metres, a scalar or (z, y) in 3D.
        scale : float or tuple, default=1.0
            Gradient amplitude factors.
        delay : float or tuple, default=0.0
            Gradient delays in ADC samples, applied as a periodic shift of
            the trajectory along the readout.
        centred : bool, default=True
            True uses acquisition order; False applies an inverse FFT shift
            along the readout.
        dtype : torch.dtype, default=None
            Complex output precision. None selects ``torch.complex128``. Tensor
            trajectories retain their device. Use ``torch.complex64`` for a
            single-precision reconstruction.

        Returns
        -------
        WaveCalibration
            PSF constructed from the prescribed trajectory.
        """
        obj = cls.__new__(cls)
        obj.image_shape = tuple(int(n) for n in image_shape)
        obj.centred = bool(centred)
        axes = len(obj.image_shape) - 1
        obj.scale = _per_axis(scale, axes, "scale")
        obj.delay = _per_axis(delay, axes, "delay")
        if dtype is None:
            dtype = torch.complex128
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Expected a complex PSF dtype")
        if isinstance(trajectory, torch.Tensor) or dtype == torch.complex64:
            from . import _shflpsf

            k = torch.as_tensor(trajectory).detach()
            if k.ndim == 1:
                k = k[:, None]
            if k.ndim != 2 or axes not in (1, 2) or k.shape[1] != axes or k.is_complex():
                raise ValueError("Expected real trajectory samples of shape (readout, encodes)")
            if len(k) < obj.image_shape[-1]:
                raise ValueError("Readout is shorter than the image")
            k = k.T.to(torch.float64).contiguous()
            if any(obj.delay):
                n = k.shape[-1]
                freq = torch.fft.rfftfreq(n, device=k.device, dtype=k.dtype)
                phase = torch.exp(-2j * math.pi * k.new_tensor(obj.delay)[:, None] * freq)
                k = torch.fft.irfft(torch.fft.rfft(k) * phase, n=n)
            k = k * k.new_tensor(obj.scale)[:, None]
            obj.psf = _shflpsf.psf(k, obj.image_shape, _per_axis(fov, axes, "fov"), centred, dtype)
        else:
            obj.psf = wave_psf(
                trajectory, obj.image_shape, fov, scale=scale, delay=delay, centred=centred
            )
        return obj

    @classmethod
    @torch.no_grad()
    def from_shuffling(
        cls, coefficient, trajectory, fov, *, support=None, readout_offset=0.0, centred=True
    ):
        """Estimate the Wave PSF from the first complex Shuffling coefficient.

        Parameters
        ----------
        coefficient : torch.Tensor
            First coefficient image, ([z,] y, x), on CPU or CUDA. The spatial
            origin is at index n // 2 on each axis.
        trajectory : torch.Tensor or WaveCalibration
            Nominal ADC trajectory in cycles/m, (readout, encodes) with
            columns y or (z, y). For a residual fit, pass the calibration used
            to reconstruct this coefficient from a prior Shuffling fit.
        fov : float or tuple of float
            Spatial fields of view in metres, including x. A scalar applies to all axes.
        support : torch.Tensor, default=None
            Boolean image mask. By default the fit uses nonzero pixels.
        readout_offset : float, default=0.0
            Constant readout k-space offset in cycles/m included in the encoding.
        centred : bool, default=True
            Return the PSF in acquisition order. False shifts the readout for
            an uncentred transform.

        Returns
        -------
        WaveCalibration
            PSF on the coefficient device with matching precision. Scale and
            delay are per-axis tensors. Delay is in ADC samples, positive for
            a delayed waveform.

        Notes
        -----
        The two columns of the cost tensor give the initial and final edge costs per axis.

        This variant of ShflPSF (Iyer et al., arXiv:2103.15881, equations 11–14)
        fits gain and delay on central planes using the supported derivative
        samples. It linearly interpolates the nominal curve with tangent extension.
        Each fit searches within ±8 percent and ±6 samples of the current response.
        Residual fits compose gains and add delays before resampling the original
        trajectory. A constant trajectory offset is unobservable. The fit is
        non-differentiable and requires spatial structure on the central planes.

        Raises
        ------
        ValueError
            For inconsistent geometry or insufficient calibration data.
        RuntimeError
            If the search fails to converge or reaches a search bound.

        Examples
        --------
        >>> import torch
        >>> from bartorch.linop import WaveCalibration
        >>> image = torch.zeros(32, 32, dtype=torch.complex64)
        >>> image[4:26, 8:24] = 1
        >>> k = 20 * torch.sin(torch.arange(64)[:, None] * (torch.pi / 16))
        >>> WaveCalibration.from_shuffling(image, k, 0.16).psf.shape
        torch.Size([32, 64])
        """
        from . import _shflpsf

        if coefficient.ndim not in (2, 3) or coefficient.dtype not in (
            torch.complex64,
            torch.complex128,
        ):
            raise ValueError("Expected one complex 2D or 3D coefficient image")
        if support is not None and (
            support.shape != coefficient.shape
            or support.device != coefficient.device
            or support.dtype != torch.bool
        ):
            raise ValueError("support must be a boolean mask on the coefficient grid and device")
        sizes = _per_axis(fov, coefficient.ndim, "fov")
        if not all(math.isfinite(x) and x > 0 for x in sizes) or not math.isfinite(readout_offset):
            raise ValueError("Require positive finite fields of view and a finite readout offset")
        shape = tuple(coefficient.shape)
        prev = None
        if isinstance(trajectory, cls):
            if (
                getattr(trajectory, "_geometry", None) != (shape, sizes, readout_offset, centred)
                or trajectory.psf.device != coefficient.device
            ):
                raise ValueError("Refinement requires a Shuffling fit with matching geometry")
            k = trajectory._nominal
            prev = (trajectory.scale, trajectory.delay)
        else:
            k = torch.as_tensor(trajectory, device=coefficient.device)
            if k.is_complex() or k.ndim != 2:
                raise ValueError("Expected real trajectory samples of shape (readout, encodes)")
            k = k.T.to(torch.float64, copy=True).contiguous()
        obj = cls.__new__(cls)
        obj.image_shape, obj.centred = shape, bool(centred)
        obj._nominal = k
        obj._geometry = (shape, sizes, readout_offset, centred)
        obj.scale, obj.delay, played, obj.cost = _shflpsf.estimate(
            coefficient, k, sizes, support, readout_offset, prev
        )
        obj.psf = _shflpsf.psf(played, shape, sizes, centred, coefficient.dtype)
        return obj

    def _bind(self, image_shape, readout, centred):
        if (
            tuple(image_shape)[-len(self.image_shape) :] != self.image_shape
            or int(readout) != self.psf.shape[-1]
            or bool(centred) != self.centred
        ):
            raise ValueError("WaveCalibration geometry or centring does not match WaveSense")
        return self.psf
