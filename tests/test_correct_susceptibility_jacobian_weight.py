"""The Jacobian weight of the susceptibility correction: a T2*-weighted pair's contrast."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from bartorch.tools import apply_susceptibility, correct_susceptibility
from bartorch.tools._correct._susceptibility import JACOBIAN_WEIGHT_FLOOR

needs_pyhysco = pytest.mark.skipif(
    importlib.util.find_spec("EPI_MRI") is None,
    reason="PyHySCO is GPL-3.0-only and an optional extra",
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
    ),
]


def weighted_pair(weight, shape=(32, 32, 24), amplitude=2.0):
    """A phantom displaced both ways along axis 0, its intensity divided by ``1 + weight * db``.

    ``weight`` 1 is the mass-preserving pair PyHySCO models; below it the
    contrast is that of an echo-planar pair whose echoes the field gradient
    also moves under T2* decay.  Returns the pair and the displacement, in
    voxels, at the cell centres.
    """
    n = shape[0]
    axes = [torch.linspace(-1, 1, k, dtype=torch.float64) for k in shape]
    _, columns, planes = torch.meshgrid(*axes, indexing="ij")
    step = 2.0 / (n - 1)
    across = torch.exp(-(columns**2 + planes**2) / 0.25)

    def shift(x):  # displacement in voxels at voxel position x along axis 0
        r = -1 + x * step
        return amplitude * across * torch.exp(-((r - 0.2) ** 2) / 0.25)

    def slope(x):  # its derivative along axis 0, per voxel
        r = -1 + x * step
        return shift(x) * (-2 * (r - 0.2) / 0.25) * step

    def phantom(x):
        r = -1 + x * step
        inside = ((r / 0.75) ** 2 + (columns / 0.8) ** 2 + (planes / 0.85) ** 2) < 1
        return inside.double() * (1 + 0.4 * torch.sin(4 * r) * torch.cos(3 * columns))

    y = torch.arange(n, dtype=torch.float64)[:, None, None].expand(shape)

    def distorted(sign):
        x = y.clone()
        for _ in range(50):  # the source of each output voxel: x + sign * shift(x) = y
            x = y - sign * shift(x)
        return phantom(x) / (1 + weight * sign * slope(x))

    return distorted(1.0), distorted(-1.0), shift(y)


@needs_pyhysco
@pytest.mark.parametrize("device", DEVICES)
def test_jacobian_weight_recovers_the_displacement_of_a_t2star_weighted_pair(device) -> None:
    up, down, shift = weighted_pair(0.4)
    up, down = up.to(device), down.to(device)
    options = dict(voxel_size=(1.0, 1.0, 1.0), alpha=30.0, max_iter=10)
    plain = correct_susceptibility(up, down, **options).field_map
    weighted = correct_susceptibility(up, down, jacobian_weight=0.4, **options).field_map
    centre = lambda f: 0.5 * (f[1:] + f[:-1]).cpu()  # noqa: E731
    inside = shift > 0.2
    slope = lambda f: float((centre(f)[inside] * shift[inside]).sum() / (shift[inside] ** 2).sum())  # noqa: E731
    assert slope(weighted) == pytest.approx(1.0, abs=0.15)
    assert abs(slope(weighted) - 1.0) < abs(slope(plain) - 1.0)


@needs_pyhysco
def test_default_jacobian_weight_leaves_the_estimate_unchanged() -> None:
    up, down, _ = weighted_pair(1.0)
    options = dict(voxel_size=(1.0, 1.0, 1.0), max_iter=4)
    default = correct_susceptibility(up, down, **options).field_map
    one = correct_susceptibility(up, down, jacobian_weight=1.0, **options).field_map
    assert torch.equal(default, one)


@needs_pyhysco
def test_echo_time_and_t2star_set_the_jacobian_weight() -> None:
    up, down, _ = weighted_pair(0.5)
    options = dict(voxel_size=(1.0, 1.0, 1.0), max_iter=4)
    derived = correct_susceptibility(up, down, echo_time=15.0, t2star=30.0, **options).field_map
    given = correct_susceptibility(up, down, jacobian_weight=0.5, **options).field_map
    assert torch.equal(derived, given)


@needs_pyhysco
def test_echo_time_past_t2star_is_clipped_to_the_floor() -> None:
    up, down, _ = weighted_pair(1.0)
    options = dict(voxel_size=(1.0, 1.0, 1.0), max_iter=2)
    derived = correct_susceptibility(up, down, echo_time=40.0, t2star=30.0, **options).field_map
    floor = correct_susceptibility(
        up, down, jacobian_weight=JACOBIAN_WEIGHT_FLOOR, **options
    ).field_map
    assert torch.equal(derived, floor)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (dict(jacobian_weight=0.0), r"in \(0, 1\]"),
        (dict(jacobian_weight=1.5), r"in \(0, 1\]"),
        (dict(echo_time=10.0), "together"),
        (dict(echo_time=10.0, t2star=30.0, jacobian_weight=0.5), "not both"),
    ],
)
def test_jacobian_weight_options_are_checked(options, match) -> None:
    with pytest.raises(ValueError, match=match):
        correct_susceptibility(
            torch.zeros(4, 4, 4), torch.zeros(4, 4, 4), voxel_size=(1.0, 1.0, 1.0), **options
        )


def _on_edges(shift):
    """The cell-centre displacement ``shift`` on the cell edges along axis 0."""
    return torch.cat([shift[:1], 0.5 * (shift[1:] + shift[:-1]), shift[-1:]])


@pytest.mark.parametrize("device", DEVICES)
def test_jacobian_weight_unwarps_a_t2star_weighted_image_to_its_phantom(device) -> None:
    up, _, shift = weighted_pair(0.4)
    phantom, _, _ = weighted_pair(0.4, amplitude=0.0)
    field = _on_edges(shift)
    options = dict(voxel_size=(1.0, 1.0, 1.0))
    full = apply_susceptibility(up.to(device), field.to(device), **options).cpu()
    weighted = apply_susceptibility(
        up.to(device), field.to(device), jacobian_weight=0.4, **options
    ).cpu()
    # Away from the phantom's edges, which linear interpolation blurs whatever the weight.
    inside = phantom > 0
    for step in (1, 2, 3):
        inside &= (phantom.roll(step, 0) > 0) & (phantom.roll(-step, 0) > 0)
    error = lambda image: float((image - phantom)[inside].norm() / phantom[inside].norm())  # noqa: E731
    assert error(weighted) < 0.005
    assert error(full) > 10 * error(weighted)


def test_default_jacobian_weight_leaves_the_unwarp_unchanged() -> None:
    up, _, shift = weighted_pair(1.0)
    field = _on_edges(shift)
    default = apply_susceptibility(up, field, voxel_size=(1.0, 1.0, 1.0))
    one = apply_susceptibility(up, field, voxel_size=(1.0, 1.0, 1.0), jacobian_weight=1.0)
    derived = apply_susceptibility(
        up, field, voxel_size=(1.0, 1.0, 1.0), echo_time=15.0, t2star=30.0
    )
    half = apply_susceptibility(up, field, voxel_size=(1.0, 1.0, 1.0), jacobian_weight=0.5)
    assert torch.equal(default, one)
    assert torch.equal(derived, half)


def test_unwarp_jacobian_weight_options_are_checked() -> None:
    with pytest.raises(ValueError, match="together"):
        apply_susceptibility(
            torch.zeros(4, 4), torch.zeros(5, 4), voxel_size=(1.0, 1.0), t2star=30.0
        )
