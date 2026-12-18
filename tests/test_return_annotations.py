"""Return annotations describe the actual public reconstruction results."""

from typing import get_type_hints

import torch

from bartorch import apps, tools
from bartorch.tools import _calib


def test_moba_return_annotation_is_dictionary():
    assert get_type_hints(apps.moba)["return"] == dict[str, torch.Tensor]


def test_rovir_fov_return_annotation_includes_tensor_and_energy_tuple():
    expected = torch.Tensor | tuple[torch.Tensor, tuple[float, ...]]
    assert get_type_hints(_calib.rovir_fov)["return"] == expected
