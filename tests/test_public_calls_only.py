"""The shipped apps are written with the public API alone.

An app is what a user assembling a reconstruction of their own reads first, so
it calls only what that user can call: the names in the ``__all__`` of
:mod:`bartorch` and of its public subpackages, and no private attribute of an
object it did not define.
"""

import ast
import importlib
from pathlib import Path

import pytest

import bartorch

APPS = Path(bartorch.__file__).parent / "apps"
PACKAGES = ("tools", "linop", "apps", "optim", "priors", "nlop", "io", "learning", "cli")
PUBLIC = {
    "bartorch": set(bartorch.__all__),
    **{
        f"bartorch.{name}": set(importlib.import_module(f"bartorch.{name}").__all__)
        for name in PACKAGES
    },
}


def _modules():
    return sorted(path for path in APPS.glob("*.py") if path.name != "__init__.py")


@pytest.mark.parametrize("path", _modules(), ids=lambda path: path.name)
def test_a_shipped_app_imports_public_names_only(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("bartorch"):
                    assert alias.name in PUBLIC, f"{path.name}:{node.lineno} imports {alias.name}"
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("bartorch"):
            assert node.level == 0 and node.module in PUBLIC, (
                f"{path.name}:{node.lineno} imports from {node.module}"
            )
            names = {alias.name for alias in node.names}
            assert names <= PUBLIC[node.module], (
                f"{path.name}:{node.lineno} imports {names - PUBLIC[node.module]}"
            )


@pytest.mark.parametrize("path", _modules(), ids=lambda path: path.name)
def test_a_shipped_app_reads_no_private_attribute_of_another_object(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Attribute):
            continue
        private = node.attr.startswith("_") and not node.attr.startswith("__")
        own = isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
        assert not private or own, f"{path.name}:{node.lineno} reads .{node.attr}"
