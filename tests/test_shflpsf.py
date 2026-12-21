"""Wave response recovery from analytic, independently blurred test objects."""

import numpy as np
import pytest
import torch

from bartorch.linop import WaveCalibration

devices = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


def _wave(t):
    env = np.sin(np.pi * np.clip((t - 4) / 119, 0, 1)) ** 2
    return env * np.stack((22 * np.sin(4 * np.pi * t / 128), 18 * np.cos(6 * np.pi * t / 128)))


@pytest.mark.parametrize("device", devices)
def test_independent_response(device):
    # Shift analytic functions in continuous time, independent of the fit interpolator.
    t = np.arange(128, dtype=float)
    k = _wave(t)
    true = np.stack([0.96 * _wave(t - 2)[0], 1.04 * _wave(t + 1)[1]])
    z = (np.arange(24) - 12) * 0.008
    y = (np.arange(32) - 16) * 0.007
    x = np.arange(128) - 64
    image = (
        (np.abs(z[:, None, None]) < 0.08) & (np.abs(y[None, :, None]) < 0.10) & (abs(x) < 32)
    ).astype(complex)
    image[..., 55:65] *= 0.4j

    def phase(q):
        return np.exp(-2j * np.pi * (z[:, None, None] * q[0] + y[None, :, None] * q[1]))

    def centered(op, a):
        return np.fft.fftshift(op(np.fft.ifftshift(a, axes=-1), axis=-1), axes=-1)

    blurred = centered(np.fft.ifft, centered(np.fft.fft, image) * phase(true - k))
    fov = (0.192, 0.224, 0.256)
    c = torch.tensor(blurred, device=device, dtype=torch.complex64)
    fit = WaveCalibration.from_shuffling(c, torch.tensor(k.T, device=device), fov)
    assert fit.psf.device == c.device and fit.psf.dtype == c.dtype
    assert (fit.cost[:, 1] < fit.cost[:, 0]).all()
    np.testing.assert_allclose(fit.scale.cpu(), [0.96, 1.04], atol=2e-4)
    np.testing.assert_allclose(fit.delay.cpu(), [2, -1], atol=0.005)
    np.testing.assert_allclose(fit.psf.cpu(), phase(true), atol=0.005)
    refined = WaveCalibration.from_shuffling(torch.tensor(image, device=device), fit, fov)
    torch.testing.assert_close(refined.delay, fit.delay, atol=0.001, rtol=0)
    with pytest.raises(ValueError, match="geometry"):
        WaveCalibration.from_shuffling(c, fit, 0.20)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("n", [65, 66])
def test_prescribed_psf(device, n):
    k = _wave(np.arange(n)).T
    args = dict(scale=(0.96, 1.04), delay=(1.34, -2.14), centred=False)
    reference = WaveCalibration.from_trajectory(k, (21, 23, 32), 0.25, **args)
    result = WaveCalibration.from_trajectory(
        torch.tensor(k, device=device), (21, 23, 32), 0.25, **args
    )
    assert result.psf.device.type == device
    torch.testing.assert_close(result.psf.cpu(), reference.psf, rtol=1e-12, atol=1e-12)


def test_mask_and_odd_padding():
    image = torch.zeros(31, 33, dtype=torch.complex128)
    image[4:26, 8:24] = 1
    support = torch.zeros_like(image, dtype=torch.bool)
    support[2:28, 4:30] = True
    image *= torch.exp(
        2j * torch.pi * 0.9 * (torch.arange(33, dtype=torch.float64) - 16) * 0.16 / 33
    )
    k = 20 * torch.sin(torch.arange(64)[:, None] * (torch.pi / 16))
    image[~support] = torch.nan
    cal = WaveCalibration.from_shuffling(
        image, k, 0.16, support=support, centred=False, readout_offset=0.9
    )
    assert cal.psf.shape == (31, 64)
    np.testing.assert_allclose(cal.scale, [1.0], atol=1e-4)
    np.testing.assert_allclose(cal.delay, [0.0], atol=0.001)
    for bad in [k[:20], k * 0, k * torch.nan, k.repeat(1, 2)]:
        with pytest.raises(ValueError):
            WaveCalibration.from_shuffling(image, bad, 0.16)
    with pytest.raises(ValueError, match="supported rows"):
        WaveCalibration.from_shuffling(image, k, 0.16, support=~torch.ones_like(support))
    with pytest.raises(ValueError, match="readout structure"):
        WaveCalibration.from_shuffling(torch.ones_like(image), k, 0.16)
