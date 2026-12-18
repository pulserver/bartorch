import math

import pytest
import torch

import bartorch
from bartorch import linop
from bartorch.tools import _grappa as tools
from bartorch.linop._spirit import _spirit_consistency

GRID = (24, 24)


def _object(grid, shift=0.0):
    y, x = torch.meshgrid(*(torch.arange(n) - n // 2 for n in grid), indexing="ij")
    disc = ((y / 8.0) ** 2 + ((x - shift) / 6.0) ** 2 < 1).to(torch.complex64)
    return disc + 0.5 * (((y - 3) / 2.0) ** 2 + ((x + shift) / 3.0) ** 2 < 1)


def _maps(grid, coils, phase=0.0):
    y, x = torch.meshgrid(*(torch.arange(n) / n for n in grid), indexing="ij")
    angles = 2 * math.pi * torch.arange(coils) / coils
    rows = [
        torch.exp(
            -(((y - 0.5 - 0.4 * math.sin(a)) ** 2) + (x - 0.5 - 0.4 * math.cos(a)) ** 2) / 0.2
        )
        * torch.exp(1j * (a + phase) * (x + y))
        for a in angles
    ]
    return torch.stack(rows).to(torch.complex64)


def _kspace(image, maps):
    coils = maps * image
    return bartorch.fft(coils, (-1, -2), unitary=True).reshape(coils.shape)


def test_smooth_coil_kspace_is_consistent_with_the_spirit_kernel_of_its_centre(
    device,
):
    kspace = _kspace(_object(GRID), _maps(GRID, 8)).to(device)
    centre = kspace[:, 6:18, 6:18]

    inconsistency = linop.SPIRiT(centre, GRID, 5)

    residual = torch.linalg.vector_norm(inconsistency(kspace)) / torch.linalg.vector_norm(kspace)
    assert residual < 0.05


def test_the_spirit_inconsistency_adjoint_satisfies_the_inner_product_identity(device):
    generator = torch.Generator().manual_seed(0)
    kernel = torch.randn(4, 4, 3, 3, dtype=torch.complex64, generator=generator).to(device)
    operator = _spirit_consistency(kernel, (8, 10))
    x = torch.randn(4, 8, 10, dtype=torch.complex64, generator=generator).to(device)
    y = torch.randn(4, 8, 10, dtype=torch.complex64, generator=generator).to(device)

    forward = torch.vdot(operator(x).flatten(), y.flatten()).item()
    backward = torch.vdot(x.flatten(), operator.H(y).flatten()).item()

    assert abs(forward - backward) <= 1e-4 * abs(forward)


def test_the_spirit_kernel_applied_in_the_image_domain_is_its_cyclic_convolution_in_kspace():
    generator = torch.Generator().manual_seed(1)
    kernel = torch.randn(3, 3, 3, 3, dtype=torch.complex64, generator=generator)
    kspace = torch.randn(3, 8, 8, dtype=torch.complex64, generator=generator)

    applied = _spirit_consistency(kernel, (8, 8))(kspace) + kspace

    direct = torch.zeros_like(kspace)
    for dy in range(3):
        for dx in range(3):
            shifted = torch.roll(kspace, shifts=(1 - dy, 1 - dx), dims=(1, 2))
            direct += torch.einsum("cd,dyx->cyx", kernel[:, :, dy, dx], shifted)
    assert torch.allclose(applied, direct, atol=1e-4)


def test_split_slice_grappa_separates_two_blipped_caipi_bands_it_was_calibrated_on():
    coils, lines = 8, GRID[0]
    images = [_object(GRID, 0.0), _object(GRID, 4.0)]
    maps = [_maps(GRID, coils, 0.0), _maps(GRID, coils, 1.5)]
    bands = torch.stack([_kspace(i, m) for i, m in zip(images, maps)])
    caipi = torch.stack([torch.ones(lines), (-1.0) ** torch.arange(lines)]).to(torch.complex64)
    collapsed = (bands * caipi[:, None, :, None]).sum(dim=0)

    kernels = tools.slice_grappa_kernel(bands, caipi)
    separated = tools.slice_grappa(collapsed, kernels)

    expected = bands * caipi[:, None, :, None]
    inner = (slice(None), slice(None), slice(2, -2), slice(2, -2))
    error = torch.linalg.vector_norm(separated[inner] - expected[inner]) / torch.linalg.vector_norm(
        expected[inner]
    )
    assert error < 0.1


@pytest.mark.parametrize("size", [4, 31])
def test_a_spirit_kernel_is_refused_when_it_is_even_or_wider_than_the_calibration(size):
    with pytest.raises(ValueError):
        tools.spirit_kernel(torch.ones(2, 12, 12, dtype=torch.complex64), size)


def _filled(kspace, cell, calibration, size):
    centre = tuple(
        slice(g // 2 - c // 2, g // 2 - c // 2 + c) for g, c in zip(kspace.shape[1:], calibration)
    )
    repeats = [-(-g // n) for g, n in zip(kspace.shape[1:], cell.shape)]
    sampled = cell.repeat(*repeats)[tuple(slice(0, g) for g in kspace.shape[1:])].to(kspace.device)
    kernels = tools.grappa_kernel(kspace[(slice(None), *centre)], cell, size)
    return tools.grappa(kspace * sampled, kernels, cell), sampled


def _error(filled, kspace):
    image = lambda k: bartorch.rss(bartorch.ifft(k, (-1, -2), unitary=True), (0,))  # noqa: E731
    return float((image(filled) - image(kspace)).norm() / image(kspace).norm())


@pytest.mark.parametrize("rate", [2, 3])
def test_grappa_restores_the_image_of_k_space_undersampled_along_one_axis(device, rate):
    grid = (48, 48)
    kspace = _kspace(_object(grid), _maps(grid, 8)).to(device)
    cell = torch.zeros(rate, 1, dtype=torch.bool)
    cell[0] = True

    filled, sampled = _filled(kspace, cell, (20, 20), (5, 5))

    assert _error(filled, kspace) < 0.05
    assert _error(kspace * sampled, kspace) > 0.3
    assert torch.equal(filled[:, sampled], kspace[:, sampled])


def test_grappa_fills_a_caipi_lattice_of_two_undersampled_axes(device):
    grid = (32, 32, 32)
    image = torch.stack([_object(grid[1:], shift) for shift in torch.linspace(-2, 2, grid[0])])
    maps = torch.stack([_maps(grid[1:], 8, phase) for phase in torch.linspace(0, 0.5, grid[0])], 1)
    kspace = bartorch.fft(maps * image, (-1, -2, -3), unitary=True).reshape(maps.shape).to(device)
    cell = torch.zeros(2, 2, 1, dtype=torch.bool)
    cell[0, 0] = cell[1, 1] = True

    filled, sampled = _filled(kspace, cell, (16, 16, 16), (3, 5, 3))

    image = lambda k: bartorch.rss(bartorch.ifft(k, (-1, -2, -3), unitary=True), (0,))  # noqa: E731
    error = float((image(filled) - image(kspace)).norm() / image(kspace).norm())
    assert error < 0.05
    assert torch.equal(filled[:, sampled], kspace[:, sampled])


def test_a_grappa_cell_that_does_not_match_the_grid_or_samples_nothing_is_refused():
    calibration = torch.ones(2, 8, 8, dtype=torch.complex64)
    with pytest.raises(ValueError, match="axes"):
        tools.grappa_kernel(calibration, torch.ones(2, 1, 1, dtype=torch.bool), 3)
    with pytest.raises(ValueError, match="samples nothing"):
        tools.grappa_kernel(calibration, torch.zeros(2, 1, dtype=torch.bool), 3)
    with pytest.raises(ValueError, match="odd"):
        tools.grappa_kernel(calibration, torch.ones(2, 1, dtype=torch.bool), 4)
    with pytest.raises(ValueError, match="does not fit"):
        tools.grappa_kernel(calibration, torch.ones(2, 1, dtype=torch.bool), 9)


def test_a_grid_shorter_than_its_lattice_period_fills_only_the_positions_it_has():
    grid = (2, 16)
    kspace = torch.randn(4, *grid, dtype=torch.complex64)
    cell = torch.tensor([[True], [False], [False]])
    kernels = tools.grappa_kernel(torch.randn(4, 8, 16, dtype=torch.complex64), cell, (3, 3))

    filled = tools.grappa(kspace * torch.tensor([[1.0], [0.0]]), kernels, cell)

    assert torch.equal(filled[:, 0], kspace[:, 0])
    assert filled[:, 1].abs().sum() > 0


def test_a_lattice_anchored_off_the_grid_origin_is_filled_where_it_skips(device):
    grid = (48, 48)
    kspace = _kspace(_object(grid), _maps(grid, 8)).to(device)
    cell = torch.tensor([[True], [False], [False]])
    sampled = torch.zeros(grid, dtype=torch.bool, device=device)
    sampled[1::3] = True
    kernels = tools.grappa_kernel(kspace[:, 14:34, 14:34], cell, (5, 5))

    filled = tools.grappa(kspace * sampled, kernels, cell, origin=(1, 0))

    assert _error(filled, kspace) < 0.05
    assert torch.equal(filled[:, sampled], kspace[:, sampled])


def test_the_lattice_cell_of_a_partial_fourier_caipi_pattern_is_its_period_from_grid_index_zero():
    cell = torch.zeros(2, 4, 1, dtype=torch.bool)
    cell[0, 1, 0] = cell[1, 3, 0] = True
    pattern = cell.repeat(6, 8, 10)
    pattern[:, :9] = False

    found = tools.lattice_cell(pattern)

    assert torch.equal(found, cell)


def test_an_empty_pattern_has_no_lattice_cell():
    with pytest.raises(ValueError, match="samples nothing"):
        tools.lattice_cell(torch.zeros(4, 4, dtype=torch.bool))


def test_the_lattice_cell_takes_a_period_that_does_not_divide_the_axis():
    cell = torch.zeros(4, 2, 1, dtype=torch.bool)
    cell[0, 0, 0] = cell[2, 1, 0] = True
    pattern = cell.repeat(34, 8, 12)[:134]

    found = tools.lattice_cell(pattern)

    assert torch.equal(found, cell)


def test_grappa_fills_an_axis_its_lattice_period_does_not_divide(device):
    grid = (50, 48)
    kspace = _kspace(_object(grid), _maps(grid, 8)).to(device)
    sampled = torch.zeros(grid, dtype=torch.bool)
    sampled[::4] = True
    cell = tools.lattice_cell(sampled)

    filled, used = _filled(kspace, cell, (24, 24), (5, 5))

    assert cell.shape == (4, 1)
    assert torch.equal(used.cpu(), sampled)
    assert _error(filled, kspace) < 0.05


def _adjoint_gap(op, device):
    torch.manual_seed(0)
    x = torch.randn(op.ishape, dtype=torch.complex64, device=device)
    y = torch.randn(op.oshape, dtype=torch.complex64, device=device)
    left = torch.vdot(op(x).flatten(), y.flatten())
    right = torch.vdot(x.flatten(), op.H(y).flatten())
    return float(abs(left - right) / abs(left))


def test_grappa_operator_fills_as_the_tool_and_its_adjoint_is_the_adjoint(device):
    kspace = _kspace(_object(GRID), _maps(GRID, 6)).to(device)
    cell = torch.tensor([[True], [False]])
    kernels = tools.grappa_kernel(kspace[:, 6:18, 6:18], cell, (3, 3))
    sampled = kspace.clone()
    sampled[:, 1::2] = 0
    mask = cell.repeat(kspace.shape[1] // 2, kspace.shape[2])
    op = linop.Grappa(kspace[:, 6:18, 6:18], mask, (3, 3))
    assert op.matches_sampling(mask)
    assert not op.matches_sampling(mask.roll(1, 0))
    assert torch.equal(op(sampled), tools.grappa(sampled, kernels, cell))
    assert _adjoint_gap(op, device) < 1e-5


def test_slice_grappa_operator_separates_as_the_tool_and_its_adjoint_is_the_adjoint(device):
    bands = torch.stack([_kspace(_object(GRID, s), _maps(GRID, 6, s)) for s in (0.0, 2.0)]).to(
        device
    )
    encoding = torch.ones(2, GRID[0], dtype=torch.complex64, device=device)
    encoding[1, 1::2] = -1
    kernels = tools.slice_grappa_kernel(bands, encoding, (3, 3))
    collapsed = (bands * encoding[:, None, :, None]).sum(0)
    op = linop.SliceGrappa(bands, encoding, (3, 3))
    assert torch.allclose(op(collapsed), tools.slice_grappa(collapsed, kernels, (3, 3)), atol=1e-5)
    assert op.oshape == (2, *collapsed.shape)
    assert _adjoint_gap(op, device) < 1e-5
