"""The uniform displacement removed before PyHySCO."""

import importlib.util
import inspect

import pytest
import torch

from bartorch.tools import correct_susceptibility
from bartorch.tools._correct._susceptibility import _profile_lag, _sampled


def _disk(centre_row: float) -> torch.Tensor:
    rows = torch.arange(96, dtype=torch.float64)[:, None, None]
    cols = torch.arange(64, dtype=torch.float64)[None, :, None]
    return (
        (((rows - centre_row) ** 2 + (cols - 32) ** 2) < 15**2).to(torch.float64).expand(96, 64, 3)
    )


def test_the_lag_of_a_pair_moved_apart_is_found_to_a_fraction_of_a_voxel():
    up, down = _disk(30.0), _disk(63.5)
    assert abs(_profile_lag(up, down, 0) - 33.5) < 0.6
    assert abs(_profile_lag(down, up, 0) + 33.5) < 0.6


def test_sampling_half_the_lag_brings_the_pair_together():
    up, down = _disk(30.0), _disk(64.0)
    offset = -0.5 * _profile_lag(up, down, 0)
    moved_up, moved_down = _sampled(up, offset, 0), _sampled(down, -offset, 0)
    assert torch.allclose(moved_up, moved_down, atol=1e-6)
    assert torch.allclose(moved_up, _disk(47.0), atol=1e-6)


def _with_fat(brain_shift: float, fat_shift: float):
    """A pair of a disk and a ring of fat around it, displaced along axis 0.

    The disk is sampled ``brain_shift`` voxels each way, the fat
    ``fat_shift``, wrapping across the field of view.
    """
    rows = torch.arange(96, dtype=torch.float64)[:, None, None]
    cols = torch.arange(64, dtype=torch.float64)[None, :, None]

    def image(sign):
        brain_rows = rows + sign * brain_shift
        radius = (brain_rows - 48) ** 2 + (cols - 32) ** 2
        brain = (radius < 22**2).to(torch.float64) * (1 + 0.3 * torch.cos(brain_rows / 3.0))
        fat_rows = (rows + sign * fat_shift) % 96
        fat_radius = (fat_rows - 48) ** 2 + (cols - 32) ** 2
        fat = 3.0 * ((fat_radius >= 24**2) & (fat_radius < 28**2)).to(torch.float64)
        return (brain + fat).expand(96, 64, 3).clone()

    return image(1.0), image(-1.0)


def test_fat_displaced_the_other_way_draws_the_profile_lag_off_the_tissue():
    # The tissue is 0.5 voxel displaced each way, the fat 12 voxels the
    # other way, wrapping: the profiles' lag follows the fat.
    up, down = _with_fat(0.5, -12.0)
    assert abs(_profile_lag(up, down, 0) - 1.0) > 10.0


def test_the_pair_is_not_prealigned_unless_asked():
    default = inspect.signature(correct_susceptibility).parameters["prealign"].default
    assert default is False


@pytest.mark.skipif(
    importlib.util.find_spec("EPI_MRI") is None,
    reason="PyHySCO is GPL-3.0-only and an optional extra",
)
def test_the_tissue_field_of_a_pair_with_fat_is_read_from_zero_not_from_the_profile_lag():
    up, down = _with_fat(0.5, -12.0)
    brain = torch.zeros(97, 64, 3, dtype=torch.bool)
    brain[30:66, 20:44] = True

    def tissue_field(**options):
        field = correct_susceptibility(up, down, voxel_size=(1.0, 1.0, 1.0), **options).field_map
        return float(field[brain].median())

    # Read from zero the tissue's field is about -0.5 voxel (the sign
    # convention of displaced_pair); rolled by half the fat's lag it is ~10.
    assert abs(tissue_field() + 0.5) < 0.25
    assert abs(tissue_field(prealign=True) + 0.5) > 5.0
