"""A known displacement field applied to an image (no PyHySCO needed)."""

import math

import pytest
import torch

from bartorch.tools import apply_susceptibility
from bartorch.tools._correct._susceptibility import _sampled
from bartorch.tools import warp


def _image(rows: int = 32, cols: int = 12) -> torch.Tensor:
    return torch.rand(rows, cols, dtype=torch.float64, generator=torch.Generator().manual_seed(0))


def _uniform(image: torch.Tensor, voxels: float, voxel: float) -> torch.Tensor:
    return torch.full((image.shape[0] + 1, image.shape[1]), voxels * voxel, dtype=torch.float64)


def test_a_uniform_field_samples_blip_up_at_x_plus_b_and_blip_down_at_x_minus_b():
    image = _image()
    field = _uniform(image, 3.0, 2.0)

    up = apply_susceptibility(image, field, voxel_size=(2.0, 1.0))
    down = apply_susceptibility(image, field, voxel_size=(2.0, 1.0), blip="down")

    torch.testing.assert_close(up, torch.roll(image, -3, dims=0))
    torch.testing.assert_close(down, torch.roll(image, 3, dims=0))


def test_a_fractional_uniform_field_at_order_one_is_the_linear_shift():
    image = _image()
    field = _uniform(image, -7.3, 1.5)

    torch.testing.assert_close(
        apply_susceptibility(image, field, voxel_size=(1.5, 1.0), order=1),
        _sampled(image, -7.3, 0),
    )


@pytest.mark.parametrize("order", [0, 1, 3])
def test_each_order_is_tools_warp_of_the_image_repeated_around_the_field_of_view(order, device):
    generator = torch.Generator().manual_seed(6)
    image = torch.randn(3, 40, 5, dtype=torch.complex64, generator=generator)
    # On a grid of 2^-11 voxels, so that the positions are exact in single
    # precision here and in tools.warp, which adds the copy's offset.
    field = torch.round(4 * 2048 * torch.randn(3, 41, 5, generator=generator)) / 2048
    centre = 0.5 * (field[:, 1:] + field[:, :-1])

    corrected = apply_susceptibility(
        image.to(device),
        field.to(device),
        voxel_size=(1.0, 1.0, 1.0),
        phase_encoding_axis=1,
        order=order,
    ).cpu()

    # Three copies along phase encoding: tools.warp of the middle one wraps.
    repeated = image.movedim(1, -1).repeat(1, 1, 3)
    displacement = torch.zeros(*repeated.shape, 1)
    displacement[..., 40:80, 0] = centre.movedim(1, -1)
    warped = warp(repeated, displacement, axes=-1, order=order)[..., 40:80].movedim(-1, 1)
    jacobian = 1 + field[:, 1:] - field[:, :-1]
    torch.testing.assert_close(corrected, warped * jacobian, rtol=1e-5, atol=1e-5)


def test_a_field_wraps_around_the_field_of_view_at_every_order(device):
    image = _image().to(device)
    for order in (0, 1, 3):
        corrected = apply_susceptibility(
            image, _uniform(image, -2.6, 1.0).to(device), voxel_size=(1.0, 1.0), order=order
        )
        across = apply_susceptibility(
            image, _uniform(image, 29.4, 1.0).to(device), voxel_size=(1.0, 1.0), order=order
        )
        rolled = apply_susceptibility(
            image.roll(5, 0),
            _uniform(image, -2.6, 1.0).to(device),
            voxel_size=(1.0, 1.0),
            order=order,
        )
        torch.testing.assert_close(across, corrected)
        torch.testing.assert_close(rolled, corrected.roll(5, 0))


def test_a_nan_stays_in_its_own_phase_encoding_line():
    image = _image()
    image[10, 3] = float("nan")
    field = torch.randn(33, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(7))

    corrected = apply_susceptibility(image, field, voxel_size=(1.0, 1.0))

    assert torch.isnan(corrected[:, 3]).any()
    assert torch.isfinite(corrected[:, [c for c in range(12) if c != 3]]).all()


def _transfer(after: torch.Tensor, before: torch.Tensor, frequency: float) -> float:
    """Amplitude ``after`` keeps of ``before`` along axis 0, at ``frequency`` of Nyquist."""
    k = round(frequency * before.shape[0] / 2)
    gain = torch.fft.fft(after.cpu(), dim=0)[k].abs().square().sum()
    return float((gain / torch.fft.fft(before.cpu(), dim=0)[k].abs().square().sum()).sqrt())


def test_a_half_voxel_round_trip_keeps_the_phase_encoding_resolution(device):
    rows = 64
    image = torch.rand(rows, 48, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    image[:4] = image[-4:] = 0  # tools.warp reads zeros beyond the ends
    image = image.to(device)
    half = torch.full((48, rows, 1), -0.5, dtype=torch.float64, device=device)
    # The blip-up image of ``image`` at a uniform half-voxel field, and back.
    distorted = warp(image.T.contiguous(), half, axes=-1, order=3).real.T.double()
    field = _uniform(image, 0.5, 1.0).to(device)
    cubic = apply_susceptibility(distorted, field, voxel_size=(1.0, 1.0))
    linear = apply_susceptibility(distorted, field, voxel_size=(1.0, 1.0), order=1)

    # Half a voxel off the grid, Keys cubic (a = -1/2) passes
    # 9/8 cos(w/2) - 1/8 cos(3w/2) of a frequency w and linear cos(w/2),
    # 0.884 and 0.707 at half Nyquist; at Nyquist both pass nothing.
    for frequency in (0.25, 0.5, 0.75):
        w = math.pi * frequency
        keys = 1.125 * math.cos(w / 2) - 0.125 * math.cos(3 * w / 2)
        assert _transfer(cubic, image, frequency) == pytest.approx(keys**2, abs=1e-4)
        assert _transfer(linear, image, frequency) == pytest.approx(
            keys * math.cos(w / 2), abs=1e-4
        )
    assert _transfer(cubic, image, 0.5) > 0.77 > 0.64 > _transfer(linear, image, 0.5)


def test_an_unknown_order_is_refused():
    image = _image()
    with pytest.raises(ValueError, match="order"):
        apply_susceptibility(image, _uniform(image, 0.5, 1.0), voxel_size=(1.0, 1.0), order=2)


def test_the_intensity_is_modulated_by_the_field_derivative_and_mass_is_kept():
    rows = 128
    x = torch.arange(rows, dtype=torch.float64)
    image = torch.exp(-(((x - 64) / 10) ** 2))[:, None].repeat(1, 4)
    edges = torch.arange(rows + 1, dtype=torch.float64) - 0.5
    field = (3.0 * torch.sin(2 * torch.pi * edges / rows))[:, None].repeat(1, 4)

    up = apply_susceptibility(image, field, voxel_size=(1.0, 1.0))
    down = apply_susceptibility(image, field, voxel_size=(1.0, 1.0), blip="down")

    # At the bump's centre the field is zero and its derivative -0.15 per voxel.
    slope = float(field[65, 0] - field[64, 0])
    assert slope == pytest.approx(-0.147, abs=1e-3)
    assert float(up[64, 0]) == pytest.approx(1 + slope)
    assert float(down[64, 0]) == pytest.approx(1 - slope)
    torch.testing.assert_close(up.sum(0), image.sum(0), rtol=1e-3, atol=0)
    torch.testing.assert_close(down.sum(0), image.sum(0), rtol=1e-3, atol=0)


def test_blip_down_with_a_field_is_blip_up_with_its_negative():
    image = _image()
    field = torch.randn(33, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(1))

    torch.testing.assert_close(
        apply_susceptibility(image, field, voxel_size=(1.2, 1.0), blip="down"),
        apply_susceptibility(image, -field, voxel_size=(1.2, 1.0)),
    )


def test_a_volume_is_corrected_slice_by_slice_along_its_phase_encoding_axis():
    volume = torch.rand(5, 16, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    field = torch.randn(5, 17, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(3))

    corrected = apply_susceptibility(
        volume, field, voxel_size=(4.0, 1.1, 1.0), phase_encoding_axis=1
    )

    for k in range(5):
        torch.testing.assert_close(
            corrected[k], apply_susceptibility(volume[k], field[k], voxel_size=(1.1, 1.0))
        )


def test_a_complex_image_is_corrected_as_its_real_and_imaginary_parts():
    image = torch.complex(_image(), _image().flip(0))
    field = torch.randn(33, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(4))

    corrected = apply_susceptibility(image, field, voxel_size=(1.0, 1.0))

    torch.testing.assert_close(
        corrected.real, apply_susceptibility(image.real, field, voxel_size=(1.0, 1.0))
    )
    torch.testing.assert_close(
        corrected.imag, apply_susceptibility(image.imag, field, voxel_size=(1.0, 1.0))
    )


def test_a_field_not_on_the_cell_edges_of_the_image_is_refused():
    image = _image()
    with pytest.raises(ValueError, match="field"):
        apply_susceptibility(image, torch.zeros(32, 12, dtype=torch.float64), voxel_size=(1.0, 1.0))
    with pytest.raises(ValueError, match="blip"):
        apply_susceptibility(
            image, torch.zeros(33, 12, dtype=torch.float64), voxel_size=(1.0, 1.0), blip="left"
        )
