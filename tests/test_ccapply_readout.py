"""A readout streamed on its own, projected onto SVD virtual channels."""

import pytest
import torch

from bartorch import tools
from bartorch.tools import _calib
from bartorch.tools import _calib as calibration_primitives


def _scan(channels=12, lines=24, samples=40):
    generator = torch.Generator().manual_seed(0)
    mixing = torch.randn(channels, 3, dtype=torch.complex64, generator=generator)
    sources = torch.randn(3, lines, samples, dtype=torch.complex64, generator=generator)
    noise = 0.05 * torch.randn(channels, lines, samples, dtype=torch.complex64, generator=generator)
    return (torch.einsum("cs,s...->c...", mixing, sources) + noise).contiguous()


def test_each_readout_projects_as_ccapply_projects_the_whole_scan(device):
    kspace = _scan()
    matrix = _calib.cc(kspace[:, None], matrix=True, svd=True)
    whole = _calib.ccapply(kspace[:, None], matrix, channels=4, svd=True)[:, 0]

    lines = [
        calibration_primitives.ccapply_readout(kspace[:, line].to(device), matrix, channels=4)
        for line in range(kspace.shape[1])
    ]

    assert lines[0].device.type == torch.device(device).type
    assert torch.allclose(torch.stack(lines, 1).cpu(), whole.cpu(), atol=1e-4)


def test_a_readout_of_other_channels_is_refused():
    matrix = torch.eye(8, dtype=torch.complex64)

    with pytest.raises(ValueError, match="channels"):
        calibration_primitives.ccapply_readout(
            torch.zeros(6, 10, dtype=torch.complex64), matrix, channels=4
        )


@pytest.mark.parametrize("channels", [0, 9])
def test_a_virtual_channel_count_outside_the_array_is_refused(channels):
    matrix = torch.eye(8, dtype=torch.complex64)

    with pytest.raises(ValueError, match="between"):
        calibration_primitives.ccapply_readout(
            torch.zeros(8, 10, dtype=torch.complex64), matrix, channels=channels
        )


def test_ccregrid_on_its_own_grid_returns_the_compression():
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(16, 8, 4, dtype=torch.complex64))
    matrix = q.mH.contiguous()
    same = calibration_primitives.ccregrid(matrix, 0.24, 16, 0.24)
    assert torch.allclose(same, matrix, atol=1e-5)


def test_ccregrid_rows_are_orthonormal_at_every_new_position():
    torch.manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(16, 8, 4, dtype=torch.complex64))
    regridded = calibration_primitives.ccregrid(q.mH.contiguous(), 0.24, 20, 0.2)
    assert regridded.shape == (20, 4, 8)
    gram = regridded @ regridded.mH
    assert torch.allclose(gram, torch.eye(4, dtype=torch.complex64).expand_as(gram), atol=1e-5)
