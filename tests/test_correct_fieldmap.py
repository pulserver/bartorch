"""Off-resonance field maps from single-echo phase."""

from __future__ import annotations

import math

import pytest
import torch

from bartorch.correct import field_map_from_phase

ECHO_TIME = 0.7e-3


def acquisition(size: int = 48, peak: float = 150.0, coils: int = 6):
    """Coil images of a phantom sitting in a localised off-resonance bump."""
    axes = [torch.linspace(-1, 1, size) for _ in range(3)]
    rows, columns, planes = torch.meshgrid(*axes, indexing="ij")
    inside = (rows**2 + columns**2 + planes**2) < 0.8**2
    phantom = inside.float() * (1.0 + 0.3 * torch.sin(5 * rows))

    # Finer than the sensitivities, so it survives the calibration low-pass.
    field = peak * torch.exp(-(((rows - 0.25) ** 2 + (columns + 0.2) ** 2 + planes**2) / 0.02))
    accrued = torch.polar(torch.ones_like(field), 2 * math.pi * field * ECHO_TIME)

    centres = torch.tensor(
        [
            [1.4, 0, 0],
            [-1.4, 0, 0],
            [0, 1.4, 0],
            [0, -1.4, 0],
            [0, 0, 1.4],
            [0, 0, -1.4],
        ]
    )[:coils]
    images = []
    for centre in centres:
        distance = (rows - centre[0]) ** 2 + (columns - centre[1]) ** 2 + (planes - centre[2]) ** 2
        sensitivity = torch.polar(torch.exp(-distance / 4.0), 0.4 * distance)
        images.append(phantom * sensitivity * accrued)
    return torch.stack(images), field, inside


def test_recovers_a_localised_field() -> None:
    coils, field, inside = acquisition()
    estimate = field_map_from_phase(coils, echo_time=ECHO_TIME, smoothing=1.0)

    hot = inside & (field > 0.5 * field.max())
    assert estimate[hot].mean().item() == pytest.approx(field[hot].mean().item(), rel=0.35)
    quiet = inside & (field < 1.0)
    assert estimate[quiet].abs().mean() < 0.15 * field.max()


def test_smoothing_trades_detail_for_quiet() -> None:
    coils, field, inside = acquisition()
    hot = inside & (field > 0.5 * field.max())
    sharp = field_map_from_phase(coils, echo_time=ECHO_TIME, smoothing=0.0)
    blunt = field_map_from_phase(coils, echo_time=ECHO_TIME, smoothing=6.0)
    # Over-smoothing spreads the bump out, so its peak comes back lower.
    assert blunt[hot].mean() < sharp[hot].mean()


def test_unambiguous_range_is_set_by_echo_time() -> None:
    coils, _, inside = acquisition(peak=100.0)
    estimate = field_map_from_phase(coils, echo_time=ECHO_TIME, smoothing=1.0)
    assert estimate[inside].abs().max() < 1.0 / (2 * ECHO_TIME)


def test_rejects_a_real_image() -> None:
    with pytest.raises(ValueError, match="complex"):
        field_map_from_phase(torch.zeros(4, 8, 8, 8), echo_time=ECHO_TIME)


def test_rejects_a_missing_coil_axis() -> None:
    with pytest.raises(ValueError, match="three spatial axes"):
        field_map_from_phase(torch.zeros(8, 8, 8, dtype=torch.complex64), echo_time=1e-3)


def test_rejects_a_nonpositive_echo_time() -> None:
    with pytest.raises(ValueError, match="echo_time"):
        field_map_from_phase(torch.zeros(2, 8, 8, 8, dtype=torch.complex64), echo_time=0.0)


def _bump(shape, peak, width, device):
    grids = torch.meshgrid(
        *[torch.arange(n, dtype=torch.float64, device=device) - n // 2 for n in shape],
        indexing="ij",
    )
    return peak * torch.exp(-sum(g**2 for g in grids) / (2 * width**2))


@pytest.mark.parametrize("shape", [(64, 64), (24, 48, 48)], ids=["2D", "3D"])
def test_laplacian_unwrapping_recovers_a_slowly_changing_phase_up_to_whole_turns(shape, device):
    from bartorch.correct import laplacian_unwrap

    true = _bump(shape, 6 * math.pi, 8.0, device)  # at most 1.4 rad per sample
    unwrapped = laplacian_unwrap(
        torch.remainder(true + math.pi, 2 * math.pi) - math.pi, ndim=len(shape)
    )
    difference = unwrapped - true

    assert torch.allclose(difference, difference.flatten()[0].expand_as(difference), atol=1e-6)
    assert float(difference.flatten()[0]) / (2 * math.pi) == pytest.approx(
        round(float(difference.flatten()[0]) / (2 * math.pi)), abs=1e-6
    )


def test_laplacian_unwrapping_only_adds_whole_turns_and_batches_leading_axes(device):
    from bartorch.correct import laplacian_unwrap

    wrapped = torch.remainder(_bump((2, 40, 40), 30.0, 3.0, device), 2 * math.pi) - math.pi
    unwrapped = laplacian_unwrap(wrapped)
    turns = (unwrapped - wrapped) / (2 * math.pi)

    assert torch.allclose(turns, torch.round(turns), atol=1e-6)
    assert torch.equal(unwrapped[0], laplacian_unwrap(wrapped[:1])[0])


def _wrapped(true):
    return torch.remainder(true + math.pi, 2 * math.pi) - math.pi


def _smooth_volume(n, scale, device):
    g = torch.linspace(-1, 1, n, dtype=torch.float64, device=device)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    true = scale * torch.exp(-((x - 0.2) ** 2 + y**2 + (z + 0.1) ** 2) * 2) + 8 * x * y
    return true, (x**2 + y**2 + z**2) < 0.8


def _congruent_error(unwrapped, true, mask):
    difference = (unwrapped.double() - true)[mask]
    turns = torch.round(difference.median() / (2 * math.pi))
    return float((difference - 2 * math.pi * turns).abs().max())


def test_romeo_unwrapping_recovers_a_phase_of_many_turns_inside_its_mask(device):
    from bartorch.correct import romeo_unwrap

    true, mask = _smooth_volume(40, 25.0, device)
    wrapped = _wrapped(true).float()
    unwrapped, reliability = romeo_unwrap(wrapped, mask=mask, return_reliability=True)

    assert _congruent_error(unwrapped, true, mask) < 1e-4
    assert torch.equal(unwrapped[~mask], wrapped[~mask])
    assert float(reliability[mask].min()) > 0.3


def test_romeo_unwrapping_follows_a_steep_phase_the_laplacian_method_does_not(device):
    from bartorch.correct import laplacian_unwrap, romeo_unwrap

    true = _bump((24, 48, 48), 6 * math.pi, 4.0, device)  # up to 2.8 rad per sample
    wrapped = _wrapped(true).float()
    inside = torch.ones_like(true, dtype=torch.bool)

    assert _congruent_error(romeo_unwrap(wrapped), true, inside) < 1e-4
    assert _congruent_error(laplacian_unwrap(wrapped, ndim=3), true, inside) > 1.0


def test_romeo_reliability_is_low_where_the_phase_is_noise(device):
    from bartorch.correct import romeo_unwrap

    true, mask = _smooth_volume(32, 10.0, device)
    generator = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.randn(true.shape, generator=generator, dtype=torch.float64).to(device)
    noisy = true + torch.where(mask, 0.1, 3.0) * noise
    _, reliability = romeo_unwrap(_wrapped(noisy).float(), return_reliability=True)

    assert float(reliability[mask].median()) > 2 * float(reliability[~mask].median())


def test_romeo_unwrapping_rejects_a_mask_of_another_shape():
    from bartorch.correct import romeo_unwrap

    with pytest.raises(ValueError, match="mask"):
        romeo_unwrap(torch.zeros(4, 4, 4), mask=torch.ones(4, 4, 5, dtype=torch.bool))


def test_laplacian_unwrapping_weights_its_free_constant(device):
    from bartorch.correct import laplacian_unwrap

    true = _bump((24, 48, 48), 6 * math.pi, 8.0, device)
    mask = true > math.pi
    wrapped = _wrapped(true)
    unwrapped = laplacian_unwrap(wrapped, ndim=3, voxel_size=(2.0, 1.0, 1.0), weight=mask)
    turns = (unwrapped - wrapped) / (2 * math.pi)

    assert torch.allclose(turns, torch.round(turns), atol=1e-6)
    assert _congruent_error(unwrapped, true, mask) < 1e-4
