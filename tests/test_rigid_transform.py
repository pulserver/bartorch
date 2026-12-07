import math

import pytest
import torch

from bartorch import linop
from bartorch.linop import _rigid
from bartorch.linop._rigid import SHEAR_AXES, split_rotation

VOXEL = (2.5e-3, 2e-3, 2e-3)


def _turn(vector):
    x, y, z = torch.as_tensor(vector, dtype=torch.float64)
    skew = torch.stack(
        [
            torch.stack([torch.zeros(()), -z, y]),
            torch.stack([z, torch.zeros(()), -x]),
            torch.stack([-y, x, torch.zeros(())]),
        ]
    ).double()
    return torch.linalg.matrix_exp(skew)


def _image(shape=(12, 21, 21)):
    nz, ny, nx = shape
    z = torch.linspace(-1, 1, nz)[:, None, None]
    y = torch.linspace(-1, 1, ny)[None, :, None]
    x = torch.linspace(-1, 1, nx)[None, None, :]
    body = torch.exp(-((x / 0.5) ** 2 + ((y - 0.1) / 0.4) ** 2 + (z / 0.55) ** 2) * 3)
    return (body * torch.exp(1j * 0.4 * x)).to(torch.complex64).contiguous()


def _product(rows):
    unit = torch.eye(3, dtype=torch.float64)
    product = unit
    for axis, row in zip(SHEAR_AXES, rows, strict=True):
        product = (unit + torch.outer(unit[axis], row)) @ product
    return product


def _relative(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-3, 0.1, 0.5])
def test_the_five_shears_of_a_rotation_multiply_back_to_it(scale):
    generator = torch.Generator().manual_seed(1)
    for _ in range(10):
        rotation = _turn(torch.randn(3, generator=generator, dtype=torch.float64) * scale)
        rows = split_rotation(rotation)
        assert all(float(row[axis]) == 0.0 for axis, row in zip(SHEAR_AXES, rows, strict=True))
        assert float((_product(rows) - rotation).abs().max()) < 1e-12


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_turn_in_one_plane_is_paeths_three_shears(axis):
    angle = 0.3
    vector = [0.0, 0.0, 0.0]
    vector[axis] = angle
    rows = split_rotation(_turn(vector))
    moving = [float(row.abs().max()) > 1e-12 for row in rows]
    assert sum(moving) == 3
    sizes = sorted(float(row.abs().max()) for row in rows if float(row.abs().max()) > 1e-12)
    assert sizes == pytest.approx(
        [math.tan(angle / 2), math.tan(angle / 2), math.sin(angle)], abs=1e-12
    )


def test_a_reflection_is_refused():
    with pytest.raises(ValueError, match="not a rotation"):
        split_rotation(torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)))


def test_a_half_turn_does_not_split():
    with pytest.raises(ValueError, match="did not settle"):
        split_rotation(torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)))


def test_a_rigid_transform_moves_a_grid_of_three_axes():
    with pytest.raises(ValueError, match=r"\(\.\.\., z, y, x\) grid"):
        linop.RigidTransform((21, 21), VOXEL)
    with pytest.raises(ValueError, match=r"\(z, y, x\) grid"):
        _rigid._Shears((21, 21), VOXEL)


def test_a_rigid_transform_keeps_the_norm_and_its_adjoint_undoes_it(device):
    image = _image().to(device)
    transform = linop.RigidTransform(
        image.shape, VOXEL, _turn([0.05, -0.03, 0.08]), [1e-3, -2e-3, 0.5e-3]
    )
    moved = transform(image)
    assert abs(float(moved.norm() / image.norm()) - 1) < 1e-5
    assert _relative(transform.adjoint(moved), image) < 1e-5
    assert _relative(moved, image) > 1e-2


def test_a_shift_of_whole_voxels_rolls_the_grid(device):
    image = _image().to(device)
    shift = [2 * VOXEL[2], -VOXEL[1], VOXEL[0]]
    moved = linop.RigidTransform(image.shape, VOXEL, shift=shift)(image)
    assert _relative(moved, torch.roll(image, shifts=(1, -1, 2), dims=(0, 1, 2))) < 1e-5


def test_a_quarter_turn_about_z_turns_the_image_counterclockwise_in_x_y(device):
    image = _image((13, 21, 21)).to(device)
    turned = linop.RigidTransform(image.shape, VOXEL, _turn([0.0, 0.0, math.pi / 2]))(image)
    assert _relative(turned, torch.rot90(image, 1, dims=(2, 1))) < 1e-5


def test_a_rigid_transform_moves_each_grid_of_a_batch_alike(device):
    image = _image().to(device)
    batch = torch.stack([image, 2j * image])
    turn, shift = _turn([0.02, 0.04, -0.03]), [0.3e-3, 0.0, -0.7e-3]
    one = linop.RigidTransform(image.shape, VOXEL, turn, shift)(image)
    both = linop.RigidTransform(batch.shape, VOXEL, turn, shift)(batch)
    assert _relative(both[0], one) < 1e-6
    assert _relative(both[1], 2j * one) < 1e-6


@pytest.mark.skipif(
    not torch.cuda.is_available() or _rigid.card_kernels("cuda") is None,
    reason="no card, or a library without the shot kernels",
)
def test_the_card_passes_of_a_rigid_transform_are_its_torch_passes(monkeypatch):
    image = _image((7, 50, 37)).cuda()
    transform = linop.RigidTransform(
        image.shape, VOXEL, _turn([0.04, -0.06, 0.05]), [1e-3, 0, 2e-3]
    )
    card = (transform(image), transform.adjoint(image))
    monkeypatch.setattr(_rigid, "card_kernels", lambda device: None)
    plain = (transform(image), transform.adjoint(image))
    for a, b in zip(card, plain, strict=True):
        assert _relative(a, b) < 1e-5
