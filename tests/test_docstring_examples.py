"""Every Examples section of the package runs and prints what it shows."""

import doctest
import importlib
import pkgutil

import pytest
import torch

import bartorch
from bartorch import tools

FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS

MODULES = sorted(
    info.name
    for info in pkgutil.walk_packages(bartorch.__path__, "bartorch.")
    if "triton" not in info.name and ".libbartorch" not in info.name
)

#: The wrappers built from BART's catalogue, whose docstrings doctest's module
#: search does not reach: their code belongs to ``bartorch._call``.
DERIVED = sorted(name for name in tools.__all__ if getattr(getattr(tools, name), "is_derived", 0))


@pytest.mark.parametrize("name", MODULES)
def test_the_examples_of_a_module_run_as_written(name):
    if "_training" in name:
        pytest.importorskip("lightning")
        pytest.importorskip("torchio")
    if name == "bartorch.interop":
        pytest.importorskip("deepinv")
    module = importlib.import_module(name)
    torch.manual_seed(0)
    failed, _ = doctest.testmod(module, optionflags=FLAGS, verbose=False)
    assert failed == 0


@pytest.mark.parametrize("name", DERIVED)
def test_the_examples_of_a_derived_tool_run_as_written(name):
    runner = doctest.DocTestRunner(optionflags=FLAGS)
    for test in doctest.DocTestFinder().find(getattr(tools, name), name, module=False, globs={}):
        torch.manual_seed(0)
        runner.run(test)
    assert runner.failures == 0
