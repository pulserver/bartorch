import ctypes
import math

import pytest
import torch

from bartorch import _finufft, linop, optim, tools
from bartorch.optim._linear import CG
from bartorch.tools._motion import _shots as motion_primitives

VOXEL = (2.5e-3, 2e-3, 2e-3)


def _scan(shape=(12, 21, 21), coils=4, shots=3):
    nz, ny, nx = shape
    z = torch.linspace(-1, 1, nz)[:, None, None]
    y = torch.linspace(-1, 1, ny)[None, :, None]
    x = torch.linspace(-1, 1, nx)[None, None, :]
    body = torch.exp(-((x / 0.55) ** 2 + ((y - 0.1) / 0.45) ** 2 + (z / 0.6) ** 2) * 3)
    spot = torch.exp(-(((x - 0.25) / 0.15) ** 2 + ((y + 0.2) / 0.2) ** 2 + (z / 0.3) ** 2) * 3)
    image = (body + 0.6 * spot).to(torch.complex64) * torch.exp(1j * 0.4 * x)
    maps = torch.stack(
        [
            torch.exp(-((y - math.cos(c)) ** 2 + (x - math.sin(c)) ** 2 + z**2) / 2.0)
            * torch.exp(1j * torch.tensor(0.7 * c))
            for c in range(coils)
        ]
    ).to(torch.complex64)
    maps = maps / maps.abs().square().sum(0).sqrt()
    masks = torch.zeros(shots, nz, ny, dtype=torch.bool)
    for shot in range(shots):
        masks[shot, :, shot::shots] = True
    return image.contiguous(), maps.contiguous(), masks


def _turn(axis, angle):
    vector = torch.zeros(3, dtype=torch.float64)
    vector[axis] = angle
    x, y, z = vector
    skew = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float64)
    return torch.linalg.matrix_exp(skew)


def _cartesian(maps, masks, image, device):
    pattern = masks.any(0)[..., None].expand(image.shape).to(torch.complex64)
    encoding = linop.CartesianSense(maps, tuple(image.shape), pattern=pattern, device=device)
    return encoding(image.to(device)).cpu()


def _relative(a, b):
    return float((a - b).norm() / b.norm())


def test_a_rigid_encoding_at_rest_is_cartesian_sense_over_the_placed_lines(device):
    image, maps, masks = _scan()
    encoding = motion_primitives.rigid_encoding(maps, masks, VOXEL, device=device)
    assert (
        _relative(encoding(image.to(device)).cpu(), _cartesian(maps, masks, image, device)) < 5e-3
    )


def test_a_shift_of_whole_voxels_reads_the_image_rolled_by_them(device):
    image, maps, masks = _scan()
    shifts = torch.tensor([[2 * VOXEL[2], -VOXEL[1], VOXEL[0]]] * 3, dtype=torch.float64)
    encoding = motion_primitives.rigid_encoding(maps, masks, VOXEL, shifts=shifts, device=device)
    rolled = torch.roll(image, shifts=(1, -1, 2), dims=(0, 1, 2))
    moved = torch.roll(maps, shifts=(1, -1, 2), dims=(1, 2, 3))
    expected = _cartesian(moved, masks, rolled, device)
    assert _relative(encoding(image.to(device)).cpu(), expected) < 5e-3


def test_a_quarter_turn_about_z_reads_the_image_turned_counterclockwise_in_x_y(device):
    image, maps, masks = _scan()
    turns = _turn(2, math.pi / 2).expand(3, 3, 3)
    encoding = motion_primitives.rigid_encoding(
        maps, masks, (VOXEL[0], 2e-3, 2e-3), turns, device=device
    )
    turned = torch.rot90(image, 1, dims=(2, 1))
    expected = _cartesian(torch.rot90(maps, 1, dims=(3, 2)), masks, turned, device)
    read = encoding(image.to(device)).cpu()
    assert _relative(read, expected) < 5e-3


def test_the_rigid_encoding_adjoint_matches_its_forward(device):
    image, maps, masks = _scan()
    turns = torch.stack([_turn(0, 0.0), _turn(0, 0.05), _turn(1, -0.04)])
    shifts = torch.tensor([[0, 0, 0], [1e-3, -2e-3, 0.5e-3], [0, 1e-3, -1e-3]], dtype=torch.float64)
    encoding = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)
    generator = torch.Generator().manual_seed(3)
    kspace = torch.randn(encoding.oshape, dtype=torch.complex64, generator=generator)
    kspace = kspace * masks.any(0)[..., None]
    forward = complex((encoding(image.to(device)).cpu().conj() * kspace).sum())
    adjoint = complex((image.conj() * encoding.H(kspace.to(device)).cpu()).sum())
    assert abs(forward - adjoint) < 1e-3 * abs(forward)


def _exact_normal(maps, masks, turns, image):
    """``A^H A x`` in double precision, from the definition rather than a transform.

    Each coil image is convolved with ``h(m) = sum_j exp(2 pi i k_j . m / n) / N``
    over every offset ``m`` it reaches; the shifts are phases of modulus one and
    do not enter.
    """
    from bartorch.tools._motion import _shots

    grid = tuple(image.shape)
    shot, partition, line = _shots._lines(masks)
    turn, move = _shots._poses(int(masks.shape[0]), turns, None)
    wavenumbers = _shots._wavenumbers(partition, line, grid, VOXEL)
    traj, _, _ = _shots._sampling(wavenumbers, shot, turn, move, grid, VOXEL)
    k = traj.double().reshape(-1, 3).flip(-1) / torch.tensor(grid, dtype=torch.float64)
    offsets = [torch.arange(1 - n, n, dtype=torch.float64) for n in grid]
    m = torch.stack(torch.meshgrid(*offsets, indexing="ij"), -1).reshape(-1, 3)
    h = torch.exp(2j * math.pi * (m @ k.T)).sum(-1) / math.prod(grid)
    doubled = tuple(2 * n for n in grid)
    kernel = torch.zeros(doubled, dtype=torch.complex128)
    kernel[tuple(slice(0, 2 * n - 1) for n in grid)] = h.reshape(*(2 * n - 1 for n in grid))
    kernel = torch.roll(kernel, shifts=tuple(1 - n for n in grid), dims=(0, 1, 2))
    coils = maps.to(torch.complex128) * image.to(torch.complex128)
    spectrum = torch.fft.fftn(coils, s=doubled, dim=(1, 2, 3)) * torch.fft.fftn(kernel)
    convolved = torch.fft.ifftn(spectrum, dim=(1, 2, 3))[:, : grid[0], : grid[1], : grid[2]]
    return (maps.to(torch.complex128).conj() * convolved).sum(0)


def _posed():
    turns = torch.stack([_turn(0, 0.0), _turn(0, 0.05), _turn(1, -0.04)])
    shifts = torch.tensor([[0, 0, 0], [1e-3, -2e-3, 0.5e-3], [0, 1e-3, -1e-3]], dtype=torch.float64)
    return turns, shifts


@pytest.mark.parametrize("toeplitz", [False, True, None])
def test_the_rigid_encoding_normal_is_the_exact_normal_to_the_transform_tolerance(device, toeplitz):
    # Measured against the double-precision normal: the two transforms 2e-4 on
    # the host and 1.7e-3 on an A40, the point spread function's sets 1.2e-4
    # and 6.6e-4, the octet kernels' function, made in double precision,
    # 2e-7 on an A40.
    image, maps, masks = _scan(shape=(6, 9, 9))
    turns, shifts = _posed()
    encoding = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, turns, shifts, toeplitz=toeplitz, device=device
    )
    exact = _exact_normal(maps, masks, turns, image)
    normal = encoding.normal(image.to(device)).cpu().to(torch.complex128)
    octets = _octets(device)
    kernel = octets if toeplitz is None else toeplitz
    error = (1e-5 if octets else 2e-3) if kernel else 5e-3
    assert _relative(normal, exact) < error
    assert encoding.plan.normal == ("kernel" if kernel else "applications")


def _octets(device) -> bool:
    return device == "cuda" and _finufft.paired_built() and _finufft.using_octet_kernels()


def test_the_rigid_encoding_applies_the_transforms_unless_asked(device):
    image, maps, masks = _scan(shape=(6, 9, 9))
    turns, shifts = _posed()
    encoding = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)
    assert encoding.plan.normal == "applications"


def test_the_rigid_encoding_normal_is_its_adjoint_after_its_forward(device):
    image, maps, masks = _scan()
    turns, shifts = _posed()
    encoding = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)
    x = image.to(device)
    assert _relative(encoding.normal(x).cpu(), encoding.H(encoding(x)).cpu()) < 1e-5


def test_a_toeplitz_rigid_encoding_has_the_adjoint_of_its_normal(device):
    # The octet normal is the exact transforms' normal, so a solve's right-hand
    # side, the encoding's adjoint of the data, is planned to match: the
    # transforms are planned at the Toeplitz tolerance rather than the
    # library's, which is left as it was.
    if not _octets(device):
        pytest.skip("the octet kernels need a CUDA build with MathDx")
    from bartorch.tools._motion import _shots

    image, maps, masks = _scan(shape=(6, 9, 9))
    turns, shifts = _posed()
    before = _finufft.tolerance()
    encoding = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, turns, shifts, toeplitz=None, device=device
    )
    assert _finufft.tolerance() == before
    with _finufft.planned_at(1e-6, 2.0):
        accurate = motion_primitives.rigid_encoding(
            maps, masks, VOXEL, turns, shifts, device=device
        )
    kspace = accurate(image.to(device))
    error = _relative(encoding.H(kspace).cpu(), accurate.H(kspace).cpu())
    assert error < 10 * _shots.TOEPLITZ_TOLERANCE


def test_rigid_encodings_over_the_same_poses_share_one_octet_function(device):
    # The function depends on the samples alone: an encoding over the same
    # poses with other maps takes over the last one made, also once the
    # encodings holding it are gone, and other poses make their own.
    if not _octets(device):
        pytest.skip("the octet kernels need a CUDA build with MathDx")
    image, maps, masks = _scan(shape=(6, 9, 9))
    turns, shifts = _posed()
    x = image.to(device)
    _finufft.drop_octet()
    _finufft.reset_counters()
    first = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, turns, shifts, toeplitz=True, device=device
    )
    normal = first.normal(x).cpu()
    del first
    again = motion_primitives.rigid_encoding(
        2 * maps, masks, VOXEL, turns, shifts, toeplitz=True, device=device
    )
    assert _finufft.octets_kept() == 1
    assert _relative(again.normal(x).cpu(), 4 * normal) < 1e-6
    others = torch.stack([_turn(0, 0.0), _turn(0, 0.06), _turn(1, -0.04)])
    other = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, others, shifts, toeplitz=True, device=device
    )
    assert _finufft.octets_kept() == 1
    exact = _exact_normal(maps, masks, others, image)
    assert _relative(other.normal(x).cpu().to(torch.complex128), exact) < 1e-5
    _finufft.drop_octet()


@pytest.mark.parametrize("toeplitz", [False, True])
def test_a_shift_leaves_the_rigid_encoding_normal_as_it_is(device, toeplitz):
    image, maps, masks = _scan()
    turns, shifts = _posed()
    moved = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, turns, shifts, toeplitz=toeplitz, device=device
    )
    still = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, turns, toeplitz=toeplitz, device=device
    )
    x = image.to(device)
    assert _relative(moved.normal(x).cpu(), still.normal(x).cpu()) < 1e-5


def test_shot_poses_fitted_from_the_image_solved_at_rest_are_the_true_poses(device):
    image, maps, masks = _scan()
    turns = torch.stack([_turn(0, 0.0), _turn(0, 0.03) @ _turn(1, -0.02), _turn(2, 0.025)])
    shifts = torch.tensor(
        [[0, 0, 0], [0.6e-3, -1.0e-3, 0.8e-3], [-0.8e-3, 0.5e-3, -0.6e-3]], dtype=torch.float64
    )
    kspace = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)(
        image.to(device)
    ).cpu()
    at_rest = motion_primitives.rigid_encoding(maps, masks, VOXEL, device=device)
    start = CG(lambda_=1e-3, maxiter=10)(kspace.to(device), at_rest).cpu()
    found, moved, solved, residual = motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, start, VOXEL, steps=4, device=device
    )
    angle = torch.arccos(((torch.einsum("sij,sij->s", found, turns) - 1) / 2).clamp(-1, 1))
    assert float(angle.max()) < 2e-3
    assert float((moved - shifts).abs().max()) < 0.05 * min(VOXEL)
    assert _relative(solved, image) < 0.2 * _relative(start, image)
    assert residual < 1e-3


def test_a_line_placed_by_two_shots_is_refused():
    image, maps, masks = _scan()
    masks[1, 0, 0] = True
    with pytest.raises(ValueError, match="more than one shot"):
        motion_primitives.rigid_encoding(maps, masks, VOXEL)


def test_shot_poses_fitted_on_the_central_half_of_k_space_are_the_true_poses(device):
    image, maps, masks = _scan(shape=(16, 33, 33))
    turns = torch.stack([_turn(0, 0.0), _turn(0, 0.03), _turn(2, -0.025)])
    shifts = torch.tensor(
        [[0, 0, 0], [0.6e-3, -1.0e-3, 0.8e-3], [-0.8e-3, 0.5e-3, -0.6e-3]], dtype=torch.float64
    )
    kspace = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)(
        image.to(device)
    ).cpu()
    at_rest = motion_primitives.rigid_encoding(maps, masks, VOXEL, device=device)
    start = CG(lambda_=1e-3, maxiter=10)(kspace.to(device), at_rest).cpu()
    found, moved, solved, _ = motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, start, VOXEL, steps=4, centre=0.5, device=device
    )
    angle = torch.arccos(((torch.einsum("sij,sij->s", found, turns) - 1) / 2).clamp(-1, 1))
    assert solved.shape == (8, 16, 16) or solved.shape == (8, 17, 17)
    assert float(angle.max()) < 3e-3
    assert float((moved - shifts).abs().max()) < 0.1 * min(VOXEL)


def test_shot_poses_of_a_thin_slab_are_true_to_a_fiftieth_of_a_voxel(device):
    image, maps, masks = _scan(shape=(8, 32, 32), coils=8, shots=2)
    masks = torch.zeros_like(masks)
    masks[0, :, 0::4], masks[1, :, 2::4] = True, True
    turns = torch.stack([_turn(0, 0.0), _turn(0, 0.04)])
    shifts = torch.tensor([[0, 0, 0], [0, 0.6e-3, -0.8e-3]], dtype=torch.float64)
    kspace = motion_primitives.rigid_encoding(maps, masks, VOXEL, turns, shifts, device=device)(
        image.to(device)
    ).cpu()
    at_rest = motion_primitives.rigid_encoding(maps, masks, VOXEL, device=device)
    start = CG(lambda_=1e-3, maxiter=20)(kspace.to(device), at_rest).cpu()
    _, moved, _, _ = motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, start, VOXEL, steps=4, iterations=60, device=device
    )
    assert float((moved - shifts).abs().max()) < 0.02 * min(VOXEL)


def _undersampled_slab_with_moving_shots():
    image, maps, masks = _scan(shape=(12, 64, 32), coils=6, shots=4)
    masks = torch.zeros(4, 12, 64, dtype=torch.bool)
    for j in range(32):
        masks[j % 4, 0::2, 2 * j] = True
    rotations = torch.stack([_turn(0, math.radians(a)) for a in (0.0, 0.05, 0.5, 0.4)])
    shifts = torch.tensor(
        [[0, 0, 0], [0, 2e-5, 0], [0, 1.5e-4, -1e-4], [0, 1.2e-4, -8e-5]], dtype=torch.float64
    )
    return image, maps, masks, rotations, shifts


def _turn_errors_deg(fitted, true):
    relative = fitted.transpose(-1, -2) @ true
    cosine = ((torch.diagonal(relative, dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.arccos(cosine))


def test_shot_poses_of_an_eightfold_undersampled_slab_are_exact_against_its_image(device):
    image, maps, masks, rotations, shifts = _undersampled_slab_with_moving_shots()
    encoding = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, rotations, shifts, device=device
    )
    kspace = encoding(image.to(device)).cpu()

    turns, moves, residual = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, device=device
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.002
    assert float((moves - shifts).norm(dim=1).max()) < 1e-3 * min(VOXEL)
    assert residual < 1e-4


def test_a_complex_gain_of_the_template_leaves_the_shot_poses_as_they_are(device):
    image, maps, masks, rotations, shifts = _undersampled_slab_with_moving_shots()
    encoding = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, rotations, shifts, device=device
    )
    kspace = encoding(image.to(device)).cpu()

    plain = motion_primitives.estimate_shot_poses(kspace, maps, masks, image, VOXEL, device=device)
    scaled = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, 0.7 * math.e ** (0.4j) * image, VOXEL, device=device
    )

    assert float(_turn_errors_deg(scaled[0], plain[0]).max()) < 1e-3
    assert float((scaled[1] - plain[1]).abs().max()) < 1e-3 * min(VOXEL)


def test_shot_pose_steps_stop_once_a_step_moves_no_voxel_by_the_tolerance(device):
    image, maps, masks, rotations, shifts = _undersampled_slab_with_moving_shots()
    encoding = motion_primitives.rigid_encoding(
        maps, masks, VOXEL, rotations, shifts, device=device
    )
    kspace = encoding(image.to(device)).cpu()

    one = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=1, device=device
    )
    loose = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=5, tolerance=1e9, device=device
    )
    tight = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=20, tolerance=1e-3, device=device
    )

    assert torch.equal(loose[0], one[0]) and torch.equal(loose[1], one[1])
    # A card's transform (cuFINUFFT) spreads about ten times less accurately
    # than FINUFFT at the same width, and the turns stop improving at 0.00265
    # degrees there; 0.002 is the bound FINUFFT's accuracy sets.
    bound = 0.002 if device == "cpu" else 0.003
    assert float(_turn_errors_deg(tight[0], rotations).max()) < bound
    assert float((tight[1] - shifts).norm(dim=1).max()) < 1e-3 * min(VOXEL)


def test_the_motion_operators_apply_the_transform_pair_and_build_no_toeplitz_kernel(
    monkeypatch,
):
    from bartorch import linop

    built = []
    plain = linop.NoncartesianSense

    def recorded(*args, **kwargs):
        built.append(kwargs.get("toeplitz", True))
        return plain(*args, **kwargs)

    monkeypatch.setattr(linop, "NoncartesianSense", recorded)
    image, maps, masks, rotations, shifts = _undersampled_slab_with_moving_shots()
    kspace = motion_primitives.rigid_encoding(maps, masks, VOXEL, rotations, shifts)(image)
    motion_primitives.estimate_shot_poses(kspace, maps, masks, image, VOXEL, steps=1)
    motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, image, VOXEL, steps=1, iterations=2
    )

    assert built and not any(built)


def _r8_caipi_slab(coils=16, shape=(10, 40, 40)):
    """A slab read at R 8 in y with a CAIPI shift per partition, its lines dealt to three shots."""
    nz, ny, nx = shape
    g = torch.Generator().manual_seed(0)
    z = torch.linspace(-1, 1, nz)[:, None, None]
    y = torch.linspace(-1, 1, ny)[None, :, None]
    x = torch.linspace(-1, 1, nx)[None, None, :]
    head = ((x / 0.8) ** 2 + (y / 0.85) ** 2 + (z / 1.2) ** 2) <= 1
    image = 0.5 * head.float()
    for _ in range(12):
        c = torch.rand(3, generator=g) - 0.5
        r = torch.rand(3, generator=g) * 0.25 + 0.08
        a = torch.rand(1, generator=g) + 0.3
        blob = ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / (2 * r[2])) ** 2
        image = image + a * (blob <= 1) * head
    image = (image * torch.exp(1j * 0.4 * x)).to(torch.complex64)
    maps = torch.stack(
        [
            torch.exp(
                -(
                    (y - 1.2 * math.cos(2 * math.pi * c / coils)) ** 2
                    + (x - 1.2 * math.sin(2 * math.pi * c / coils)) ** 2
                    + (z - (0.6 if c % 2 else -0.6)) ** 2
                )
                / 0.5
            )
            * torch.exp(1j * torch.tensor(0.7 * c))
            for c in range(coils)
        ]
    ).to(torch.complex64)
    maps = maps / maps.abs().square().sum(0).sqrt()
    masks = torch.zeros(3, nz, ny, dtype=torch.bool)
    for p in range(nz):
        for j, line in enumerate(range((3 * p) % 8, ny, 8)):
            masks[j % 3, p, line] = True
    deg = math.radians
    turns = torch.stack(
        [
            _turn(0, 0.0),
            _turn(0, deg(0.2)) @ _turn(1, deg(-0.2)) @ _turn(2, deg(0.1)),
            _turn(1, deg(0.15)) @ _turn(2, deg(-0.25)),
        ]
    )
    shifts = torch.tensor(
        [[0, 0, 0], [0.25e-3, -0.2e-3, 0.15e-3], [-0.2e-3, 0.3e-3, -0.1e-3]], dtype=torch.float64
    )
    return image.contiguous(), maps.contiguous(), masks, turns, shifts


def _recovered(found, moved, turns, shifts):
    """Fraction of the true relative poses found: turns in radians, shifts in mm read as degrees."""

    def vector(rotations, displacements):
        r = rotations
        w = (
            torch.stack(
                [r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], -1
            )
            / 2
        )
        return torch.cat([w, displacements / 1e-3 * math.radians(1)], -1)[1:]

    f, t = vector(found, moved), vector(turns, shifts)
    return float((f * t).sum() / (t * t).sum())


def test_joint_poses_at_r8_from_rest_run_until_the_steps_stop_moving_a_voxel(device):
    # Truncated conjugate gradients recover a fraction of the pose per step at R 8: three
    # steps of forty iterations recover about 0.8 of it here, the steps to a fiftieth of a
    # voxel more than 0.95. Sixteen coils: with eight, R 8 reads as many samples as the
    # image has unknowns and the image absorbs the motion.
    image, maps, masks, turns, shifts = _r8_caipi_slab()
    voxel = (1.6e-3, 1e-3, 1e-3)
    kspace = motion_primitives.rigid_encoding(maps, masks, voxel, turns, shifts, device=device)(
        image.to(device)
    ).cpu()
    at_rest = motion_primitives.rigid_encoding(maps, masks, voxel, device=device)
    start = CG(lambda_=1e-3, maxiter=20)(kspace.to(device), at_rest).cpu()
    found, moved, _, _ = motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, start, voxel, steps=20, tolerance=0.02, device=device
    )
    assert _recovered(found, moved, turns, shifts) > 0.95


def _shot_poses(shots=3):
    turns = torch.stack(
        [
            _turn(0, 0.03) @ _turn(1, -0.02) @ _turn(2, 0.04),
            _turn(2, -0.05) @ _turn(0, 0.01),
            _turn(1, 0.02),
        ]
    )[:shots]
    shifts = torch.tensor(
        [[1e-3, -0.5e-3, 0.7e-3], [-0.6e-3, 1.1e-3, -0.4e-3], [0.2e-3, 0.3e-3, -0.1e-3]],
        dtype=torch.float64,
    )[:shots]
    return turns, shifts


def _dot_test(encoding, image, device):
    generator = torch.Generator().manual_seed(3)
    kspace = torch.randn(encoding.oshape, dtype=torch.complex64, generator=generator).to(device)
    left = torch.vdot(encoding(image).flatten(), kspace.flatten())
    right = torch.vdot(image.flatten(), encoding.adjoint(kspace).flatten())
    return float(abs(left - right) / abs(left))


def test_a_shot_sense_at_rest_is_cartesian_sense_over_the_placed_lines(device):
    image, maps, masks = _scan()
    encoding = motion_primitives.ShotSense(maps, masks, VOXEL, device=device).posed()
    assert (
        _relative(encoding(image.to(device)).cpu(), _cartesian(maps, masks, image, device)) < 1e-5
    )


def test_with_even_sensitivities_a_posed_shot_sense_reads_what_the_rigid_encoding_reads(device):
    image, _, masks = _scan()
    even = torch.ones((1, *image.shape), dtype=torch.complex64)
    turns, shifts = _shot_poses()
    shear = motion_primitives.ShotSense(even, masks, VOXEL, device=device).posed(turns, shifts)
    nufft = motion_primitives.rigid_encoding(even, masks, VOXEL, turns, shifts, device=device)
    read = shear(image.to(device)).cpu()
    assert _relative(read, nufft(image.to(device)).cpu()) < 2e-3
    assert _relative(read, _cartesian(even, masks, image, device)) > 2e-2


def test_a_phase_the_object_carries_reads_what_the_rigid_encoding_reads_where_it_moves(device):
    image, _, masks = _scan()
    nz, ny, nx = image.shape
    z = torch.linspace(-1, 1, nz)[:, None, None]
    y = torch.linspace(-1, 1, ny)[None, :, None]
    x = torch.linspace(-1, 1, nx)[None, None, :]
    carried = torch.exp(1j * (2.0 * x - 1.5 * y * z + z)).to(torch.complex64)[None]
    turns, shifts = _shot_poses()
    nufft = motion_primitives.rigid_encoding(carried, masks, VOXEL, turns, shifts, device=device)
    expected = nufft(image.to(device)).cpu()
    moving = motion_primitives.ShotSense(
        carried, masks, VOXEL, device=device, moving_phase=carried[0]
    )
    fixed = motion_primitives.ShotSense(carried, masks, VOXEL, device=device)
    assert _relative(moving.posed(turns, shifts)(image.to(device)).cpu(), expected) < 2e-3
    assert _relative(fixed.posed(turns, shifts)(image.to(device)).cpu(), expected) > 2e-2
    at_rest = moving.posed()(image.to(device)).cpu()
    assert _relative(at_rest, fixed.posed()(image.to(device)).cpu()) < 1e-5


def test_the_shot_sense_adjoint_matches_its_forward_and_its_normal_is_their_product(device):
    image, maps, masks = _scan()
    image = image.to(device)
    turns, shifts = _shot_poses()
    base = motion_primitives.ShotSense(maps, masks, VOXEL, device=device, moving_phase=maps[0])
    for encoding in (base.posed(turns, shifts), base.posed(turns, shifts, phase=1j * image.sgn())):
        assert _dot_test(encoding, image, device) < 1e-5
        assert _relative(encoding.normal(image), encoding.adjoint(encoding(image))) < 1e-5


def test_a_phase_posed_with_the_shots_multiplies_the_image_before_the_turn(device):
    image, maps, masks = _scan()
    image = image.to(device)
    phase = torch.exp(1j * image.abs() * 3)
    turns, shifts = _shot_poses()
    base = motion_primitives.ShotSense(maps, masks, VOXEL, device=device)
    plain, phased = base.posed(turns, shifts), base.posed(turns, shifts, phase=phase)
    assert _relative(phased(image), plain(phase * image)) < 1e-6
    assert _relative(phased.normal(image), phase.conj() * plain.normal(phase * image)) < 1e-6
    composed = plain @ linop.Diagonal(phase, tuple(image.shape))
    assert _relative(phased.normal(image), composed.normal(image)) < 1e-6


def test_posing_a_shot_sense_again_builds_nothing_at_rest(device, monkeypatch):
    from bartorch.tools._motion import _shots

    image, maps, masks = _scan()
    made = []
    original = _shots._ShotLines.__init__

    def counted(self, *args, **kwargs):
        made.append(1)
        original(self, *args, **kwargs)

    monkeypatch.setattr(_shots._ShotLines, "__init__", counted)
    base = motion_primitives.ShotSense(maps, masks, VOXEL, device=device)
    held = (base.maps.data_ptr(), [id(lines) for lines in base.shots])
    turns, shifts = _shot_poses()
    first = base.posed(turns, shifts)(image.to(device)).cpu()
    second = base.posed(turns.flip(0), -shifts)(image.to(device)).cpu()
    base.posed(turns, shifts).normal(image.to(device))
    assert len(made) == masks.shape[0]
    assert held == (base.maps.data_ptr(), [id(lines) for lines in base.shots])
    assert _relative(first, second) > 1e-2


@pytest.mark.skipif(
    not torch.cuda.is_available() or linop._rigid.card_kernels("cuda") is None,
    reason="no card, or a library without the shot kernels",
)
@pytest.mark.parametrize("shape, shots", [((12, 21, 21), 3), ((7, 50, 37), 1)])
def test_the_card_passes_of_a_shot_sense_are_its_torch_passes(monkeypatch, shape, shots):
    image, maps, masks = _scan(shape=shape, coils=5, shots=shots)
    if shots == 1:
        # More rows than a pass of the card makes.
        masks[0] = False
        masks[0, :, 3:43] = True
    image = image.cuda()
    turns, shifts = _shot_poses(shots)
    encoding = motion_primitives.ShotSense(maps, masks, VOXEL, device="cuda").posed(turns, shifts)
    kspace = encoding(image)
    card = (kspace, encoding.adjoint(kspace), encoding.normal(image))
    monkeypatch.setattr(linop._rigid, "card_kernels", lambda device: None)
    plain = (encoding(image), encoding.adjoint(kspace), encoding.normal(image))
    for a, b in zip(card, plain, strict=True):
        assert _relative(a, b) < 1e-5


def test_a_shot_sense_refuses_masks_off_the_grid_of_its_maps():
    _, maps, masks = _scan()
    with pytest.raises(ValueError, match="over the maps' grid"):
        motion_primitives.ShotSense(maps, masks[:, :, :-1], VOXEL)
    with pytest.raises(ValueError, match=r"maps must be \(coils, z, y, x\)"):
        motion_primitives.ShotSense(maps[0], masks, VOXEL)


def test_a_shot_without_lines_reads_nothing(device):
    image, maps, masks = _scan()
    image = image.to(device)
    turns, shifts = _shot_poses()
    empty = torch.cat([masks, torch.zeros_like(masks[:1])])
    many = motion_primitives.ShotSense(maps, empty, VOXEL, device=device).posed(
        torch.cat([turns, turns[:1]]), torch.cat([shifts, shifts[:1]])
    )
    few = motion_primitives.ShotSense(maps, masks, VOXEL, device=device).posed(turns, shifts)
    kspace = few(image)
    assert _relative(many(image), kspace) < 1e-6
    assert _relative(many.adjoint(kspace), few.adjoint(kspace)) < 1e-6
    assert _relative(many.normal(image), few.normal(image)) < 1e-6


def _host(pointer: int, *shape) -> torch.Tensor:
    """The complex64 host memory at ``pointer`` as a tensor of ``shape``, without a copy."""
    count = math.prod(shape)
    array = (ctypes.c_float * (2 * count)).from_address(pointer)
    return torch.frombuffer(array, dtype=torch.float32).view(torch.complex64).reshape(shape)


class _HostRows:
    """The shot kernels of ``rows.cu`` on host memory, as its header states them.

    ``fail`` makes every pass report that CUDA error.
    """

    def __init__(self, fail=0):
        self.fail = fail

    def bartorch_rows_built(self):
        return 1

    def bartorch_rows_read(self, maps, image, transform, read, coils, nz, ny, nx, rows, stream):
        assert stream is None
        maps, image = _host(maps, coils, nz, ny, nx), _host(image, nz, ny, nx)
        made = torch.einsum("jy,czyx,zyx->czjx", _host(transform, rows, ny), maps, image)
        _host(read, coils, nz, rows, nx)[:] = made
        return self.fail

    def bartorch_rows_spread(self, maps, read, transform, image, coils, nz, ny, nx, rows, stream):
        maps, read = _host(maps, coils, nz, ny, nx), _host(read, coils, nz, rows, nx)
        transform = _host(transform, rows, ny)
        made = torch.einsum("jy,czyx,czjx->zyx", transform.conj(), maps.conj(), read)
        _host(image, nz, ny, nx)[:] = made
        return self.fail

    def bartorch_rows_fold(self, read, kernels, coils, nz, rows, nx, stream):
        read = _host(read, coils, nz, rows, nx)
        read[:] = torch.einsum("jzw,cwjx->czjx", _host(kernels, rows, nz, nz), read.clone())
        return self.fail

    def bartorch_shear_pass(
        self, src, dst, batch, nz, ny, nx, axis, slope_lo, slope_hi, moved, conjugate, stream
    ):
        slopes = torch.zeros(3, dtype=torch.float64)
        slopes[[other for other in range(3) if other != axis]] = torch.tensor(
            [slope_lo, slope_hi], dtype=torch.float64
        )
        ramp = linop._rigid._ramp((nz, ny, nx), axis, slopes, moved, "cpu")
        grid = _host(src, batch, nz, ny, nx).clone()
        spectrum = torch.fft.fft(grid, dim=-1 - axis) * (ramp.conj() if conjugate else ramp)
        _host(dst, batch, nz, ny, nx)[:] = torch.fft.ifft(spectrum, dim=-1 - axis)
        return self.fail


def test_the_shot_passes_called_through_the_abi_are_the_torch_passes(monkeypatch):
    image, maps, masks = _scan(coils=3)
    turns, shifts = _shot_poses()
    encoding = motion_primitives.ShotSense(maps, masks, VOXEL, device="cpu").posed(turns, shifts)
    kspace = encoding(image)
    plain = (kspace, encoding.adjoint(kspace), encoding.normal(image))
    batch = torch.stack([image, 1j * image])
    moved = linop.RigidTransform(batch.shape, VOXEL, turns[0], shifts[0])
    plain_moved = (moved(batch), moved.adjoint(batch))
    monkeypatch.setattr(linop._rigid, "card_kernels", lambda device: _HostRows())
    called = motion_primitives.ShotSense(maps, masks, VOXEL, device="cpu").posed(turns, shifts)
    host = (called(image), called.adjoint(kspace), called.normal(image))
    for a, b in zip(host + (moved(batch), moved.adjoint(batch)), plain + plain_moved, strict=True):
        assert _relative(a, b) < 1e-5


def test_a_pass_that_fails_on_the_card_raises(monkeypatch):
    image, maps, masks = _scan(coils=2)
    monkeypatch.setattr(linop._rigid, "card_kernels", lambda device: _HostRows(fail=700))
    base = motion_primitives.ShotSense(maps, masks, VOXEL, device="cpu")
    with pytest.raises(RuntimeError, match="bartorch_rows_read failed with CUDA error 700"):
        base._read(base.shots[0], image)


def test_the_shot_kernels_are_those_of_a_library_built_with_them():
    from bartorch._lib import library

    assert linop._rigid.card_kernels("cpu") is None
    built = bool(library().bartorch_rows_built())
    assert (linop._rigid.card_kernels("cuda") is not None) == built


def _steep_maps(shape, coils=8):
    nz, ny, nx = shape
    z = torch.linspace(-1, 1, nz)[:, None, None]
    y = torch.linspace(-1, 1, ny)[None, :, None]
    x = torch.linspace(-1, 1, nx)[None, None, :]
    maps = torch.stack(
        [
            torch.exp(-((y - 1.1 * math.cos(c)) ** 2 + (x - 1.1 * math.sin(c)) ** 2 + z**2) / 0.4)
            * torch.exp(1j * torch.tensor(0.7 * c))
            for c in range(coils)
        ]
    ).to(torch.complex64)
    return (maps / maps.abs().square().sum(0).sqrt()).contiguous()


def _head_in_fixed_coils(device):
    image, _, _ = _scan(shape=(12, 32, 32), coils=1, shots=4)
    maps = _steep_maps(image.shape)
    masks = torch.zeros(4, 12, 32, dtype=torch.bool)
    for j in range(16):
        masks[j % 4, 0::2, 2 * j] = True
    rotations = torch.stack([_turn(0, 0.0), _turn(1, 0.02), _turn(1, 0.035), _turn(0, 0.03)])
    shifts = torch.tensor(
        [[0, 0, 0], [1.5e-3, 0, 0.5e-3], [2.5e-3, 0, 1e-3], [0, -1e-3, 1e-3]], dtype=torch.float64
    )
    kspace = (
        motion_primitives.ShotSense(maps, masks, VOXEL, device=device)
        .posed(rotations, shifts)(image.to(device))
        .cpu()
    )
    return image, maps, masks, rotations, shifts, kspace


def test_shot_poses_of_a_head_turning_in_fixed_coils_are_exact_when_fitted_with_fixed_coils(device):
    image, maps, masks, rotations, shifts, kspace = _head_in_fixed_coils(device)

    turns, moves, residual = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=8, fixed_coils=True, device=device
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.01
    assert float((moves - shifts).norm(dim=1).max()) < 0.01 * min(VOXEL)
    assert residual < 1e-3


def test_a_head_turning_in_fixed_coils_fitted_with_moving_coils_reads_less_than_its_motion(device):
    image, maps, masks, rotations, shifts, kspace = _head_in_fixed_coils(device)

    _, moves, _ = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=8, device=device
    )

    assert float((moves - shifts).norm(dim=1).max()) > 0.05 * min(VOXEL)


def test_a_moving_phase_is_refused_without_fixed_coils():
    image, maps, masks = _scan()
    kspace = torch.zeros((maps.shape[0], *image.shape), dtype=torch.complex64)
    with pytest.raises(ValueError, match="fixed coils"):
        motion_primitives.estimate_shot_poses(
            kspace, maps, masks, image, VOXEL, moving_phase=maps[0]
        )


def test_shot_poses_of_a_head_carrying_a_moving_phase_in_fixed_coils_are_exact(device):
    image, maps, masks, rotations, shifts, _ = _head_in_fixed_coils(device)
    kspace = (
        motion_primitives.ShotSense(maps, masks, VOXEL, device=device, moving_phase=maps[0])
        .posed(rotations, shifts)(image.to(device))
        .cpu()
    )

    turns, moves, _ = motion_primitives.estimate_shot_poses(
        kspace,
        maps,
        masks,
        image,
        VOXEL,
        steps=8,
        fixed_coils=True,
        moving_phase=maps[0],
        device=device,
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.01
    assert float((moves - shifts).norm(dim=1).max()) < 0.01 * min(VOXEL)


def test_shot_poses_in_fixed_coils_fitted_on_the_central_k_space_are_true_to_a_tenth_of_a_degree(
    device,
):
    image, maps, masks, rotations, shifts, kspace = _head_in_fixed_coils(device)

    turns, moves, _ = motion_primitives.estimate_shot_poses(
        kspace, maps, masks, image, VOXEL, steps=8, centre=0.75, fixed_coils=True, device=device
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.1
    assert float((moves - shifts).norm(dim=1).max()) < 0.02 * min(VOXEL)


def test_shot_poses_and_image_of_a_head_turning_in_fixed_coils_are_jointly_exact_with_fixed_coils(
    device,
):
    image, maps, masks, rotations, shifts, kspace = _head_in_fixed_coils(device)
    for shot in range(masks.shape[0]):
        masks[shot] = False
    for line in range(masks.shape[2]):
        masks[line % 4, :, line] = True
    kspace = (
        motion_primitives.ShotSense(maps, masks, VOXEL, device=device)
        .posed(rotations, shifts)(image.to(device))
        .cpu()
    )
    rotations = rotations @ rotations[0].T
    start = motion_primitives.ShotSense(maps, masks, VOXEL).posed().H(kspace)

    turns, moves, solved, residual = motion_primitives.estimate_rigid_motion(
        kspace, maps, masks, start, VOXEL, steps=10, iterations=60, fixed_coils=True, device=device
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.01
    assert float((moves - shifts).norm(dim=1).max()) < 0.01 * min(VOXEL)
    assert residual < 1e-3


def test_a_joint_fit_refuses_a_moving_phase_without_fixed_coils():
    image, maps, masks, _, _, kspace = _head_in_fixed_coils("cpu")

    with pytest.raises(ValueError, match="moving phase"):
        motion_primitives.estimate_rigid_motion(
            kspace, maps, masks, image, VOXEL, moving_phase=maps[0]
        )


def _phase_moving_with_the_head(shape):
    z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    return torch.exp(1j * (0.8 * x + 0.5 * y - 0.3 * z)).to(torch.complex64)


def test_a_joint_fit_reads_a_phase_moving_with_the_head_and_returns_the_image_without_it(device):
    image, maps, masks, rotations, shifts, _ = _head_in_fixed_coils(device)
    for shot in range(masks.shape[0]):
        masks[shot] = False
    for line in range(masks.shape[2]):
        masks[line % 4, :, line] = True
    phase = _phase_moving_with_the_head(image.shape)
    encoding = motion_primitives.ShotSense(maps, masks, VOXEL, device=device, moving_phase=phase)
    kspace = encoding.posed(rotations, shifts)(image.to(device)).cpu()
    rotations = rotations @ rotations[0].T
    start = motion_primitives.ShotSense(maps, masks, VOXEL, moving_phase=phase).posed().H(kspace)

    turns, moves, solved, residual = motion_primitives.estimate_rigid_motion(
        kspace,
        maps,
        masks,
        start,
        VOXEL,
        steps=10,
        iterations=60,
        fixed_coils=True,
        moving_phase=phase,
        device=device,
    )

    assert float(_turn_errors_deg(turns, rotations).max()) < 0.01
    assert float((moves - shifts).norm(dim=1).max()) < 0.01 * min(VOXEL)
    assert residual < 1e-3
    assert tools.nrmse(solved.abs(), image.abs()) < 0.05


def test_a_joint_fit_on_the_central_k_space_takes_the_moving_phase_onto_its_grid(device):
    image, maps, masks, _, _, kspace = _head_in_fixed_coils(device)
    phase = _phase_moving_with_the_head(image.shape)

    turns, moves, solved, residual = motion_primitives.estimate_rigid_motion(
        kspace,
        maps,
        masks,
        image,
        VOXEL,
        steps=1,
        iterations=5,
        centre=0.5,
        fixed_coils=True,
        moving_phase=phase,
        device=device,
    )

    assert turns.shape == (masks.shape[0], 3, 3)
    assert moves.shape == (masks.shape[0], 3)
    assert torch.isfinite(turns).all() and torch.isfinite(moves).all()
    assert math.isfinite(residual)
