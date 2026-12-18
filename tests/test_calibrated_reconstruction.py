"""Parity of calibrated reconstruction APIs and the underlying numerical routines."""

import torch

from bartorch import apps, linop, tools
from bartorch.tools import _calib
from bartorch.tools._correct import _epi, _susceptibility
from bartorch.tools._motion import _shots


def test_noise_whitening_and_reuse(device):
    noise = torch.randn(4, 1024, dtype=torch.complex64, device=device)
    readout = noise[:, :32].contiguous()
    reference, matrix = _calib.whiten(
        readout.reshape(4, 1, 1, -1), noise.reshape(4, 1, 1, -1), return_matrix=True
    )
    transform = tools.NoiseWhitening(noise, dwell_us=2.0)
    assert torch.allclose(transform(readout), reference.reshape_as(readout), atol=1e-5)
    restored = tools.NoiseWhitening.from_matrix(matrix.reshape(4, 4), 2.0)
    assert torch.allclose(restored(readout, 8.0), 2 * transform(readout), atol=1e-5)


def test_coil_compression_is_the_bart_projection(device):
    data = torch.randn(4, 1, 12, 16, dtype=torch.complex64, device=device)
    compression = tools.CoilCompression(data, 2)
    reference = _calib.ccapply(
        data, compression.bart_matrix.reshape(4, 4, 1, 1, 1), channels=2, svd=True
    )
    assert torch.allclose(compression(data), reference, atol=1e-5)
    restored = tools.CoilCompression.from_projection(compression.projection)
    assert torch.equal(restored(data), compression(data))


def test_ramp_resampling_has_an_adjoint_and_a_batch_application(device):
    k = torch.linspace(-0.4, 0.4, 12)
    target = torch.linspace(-0.4, 0.4, 8)
    operator = linop.RampResampling(k, target, 8)
    x = torch.randn(12, dtype=torch.complex64, device=device)
    y = torch.randn(8, dtype=torch.complex64, device=device)
    matrix = _epi.epi_ramp_operator(k, target, 8).to(device)
    assert torch.allclose(operator(x), matrix @ x, atol=1e-5)
    assert torch.allclose(torch.vdot(operator(x), y), torch.vdot(x, operator.H(y)), atol=1e-5)
    assert torch.allclose(operator.apply_readouts(x.expand(3, -1)), operator(x).expand(3, -1))


def test_epi_correction_restores_coefficients_and_reuses_matrix():
    data = torch.randn(4, 32, dtype=torch.complex64)
    phase = torch.tensor([0.3, -0.5])
    model = tools.EpiPhaseCorrection.from_coefficients(phase)
    reference = _epi.correct_lines([(data, True)], phase)[0]
    assert torch.allclose(model(data, reversed=True), reference)
    matrix = model.matrix(32)
    assert model.matrix(32) is matrix
    assert torch.allclose(data @ matrix, reference, atol=1e-5)


def test_partial_fourier_exposes_mask_geometry():
    sampled = torch.zeros(16, 16, dtype=torch.bool)
    sampled[:, :10] = True
    model = apps.PartialFourier(sampled)
    assert model.axes == (1,)
    assert model.ranges == (None, (0, 9))


def test_displacement_application_matches_the_reference(device):
    image = torch.rand(12, 16, device=device)
    field = torch.zeros(13, 16, device=device)
    model = tools.SusceptibilityCorrection.from_displacement(field, voxel_size=(1.0, 1.0))
    assert torch.equal(
        model.apply(image),
        _susceptibility.apply_susceptibility(image, field, voxel_size=(1.0, 1.0)),
    )


def test_shot_sense_binds_both_coil_frames(device):
    maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64, device=device)
    image = torch.randn(4, 8, 8, dtype=torch.complex64, device=device)
    masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    masks[0, :, ::2] = True
    masks[1, :, 1::2] = True
    voxel = (2e-3,) * 3
    for frame, expected in (
        ("scanner", _shots.ShotSense(maps, masks, voxel, device=device).posed()),
        ("object", _shots.rigid_encoding(maps, masks, voxel, device=device)),
    ):
        model = linop.ShotSense(maps, masks, voxel, coil_frame=frame, device=device)
        assert torch.allclose(model.posed()(image), expected(image), atol=1e-4)
