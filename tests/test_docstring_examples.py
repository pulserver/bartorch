"""Every Examples section of the package runs and prints what it shows."""

import doctest
import importlib
import pkgutil

import pytest
import torch

import bartorch

MODULES = sorted(
    info.name
    for info in pkgutil.walk_packages(bartorch.__path__, "bartorch.")
    if "_training" not in info.name and "triton" not in info.name
)


@pytest.mark.parametrize("name", MODULES)
def test_the_examples_of_a_module_run_as_written(name):
    module = importlib.import_module(name)
    torch.manual_seed(0)
    failed, _ = doctest.testmod(
        module,
        optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS,
        verbose=False,
    )
    assert failed == 0
