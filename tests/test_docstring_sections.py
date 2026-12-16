"""Every public object documents its parameters and returns, with an example.

Public means listed in the ``__all__`` of :mod:`bartorch` or of one of its
public subpackages.  A public method of a public class documents its
parameters and what it returns; the class carries the example.
"""

import enum
import importlib
import importlib.util
import inspect

import pytest

import bartorch

PACKAGES = (
    "",
    "tools",
    "linop",
    "apps",
    "optim",
    "priors",
    "nlop",
    "io",
    "learning",
    "cli",
    "interop",
)

#: Hooks of ``torch.nn.Module``, ``lightning.LightningModule`` and ``torchio``'s
#: transforms, which a subclass overrides with the base's contract.
HOOKS = {
    "forward",
    "extra_repr",
    "transfer_batch_to_device",
    "configure_optimizers",
    "training_step",
    "validation_step",
    "on_validation_epoch_end",
    "apply_transform",
}


def _section(doc, name):
    return f"{name}\n{'-' * len(name)}" in doc


def _takes_arguments(obj):
    try:
        names = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return False
    return any(name not in ("self", "cls") for name in names)


def _returns_nothing(obj):
    try:
        annotation = inspect.signature(obj).return_annotation
    except (TypeError, ValueError):
        return False
    return annotation is None or annotation == "None"


def _public():
    for package in PACKAGES:
        if package == "learning" and importlib.util.find_spec("lightning") is None:
            continue
        module = importlib.import_module(f"bartorch.{package}" if package else "bartorch")
        for name in module.__all__:
            obj = getattr(module, name)
            if callable(obj) and not inspect.ismodule(obj):
                yield f"{module.__name__}.{name}", obj


def _methods(cls):
    for name, member in vars(cls).items():
        if name.startswith("_") or name in HOOKS:
            continue
        if inspect.isfunction(member) or isinstance(member, (staticmethod, classmethod)):
            yield name, getattr(cls, name)


def _missing(obj, *, method=False):
    doc = inspect.getdoc(obj) or ""
    is_class = inspect.isclass(obj)
    is_enum = is_class and issubclass(obj, enum.Enum)
    # A protocol states methods to implement; it is never constructed.
    is_protocol = is_class and getattr(obj, "_is_protocol", False)
    missing = []
    if not method and not _section(doc, "Examples"):
        missing.append("Examples")
    if not (is_enum or is_protocol) and _takes_arguments(obj) and not _section(doc, "Parameters"):
        missing.append("Parameters")
    documented = _section(doc, "Returns") or _section(doc, "Yields")
    if not is_class and not documented and not _returns_nothing(obj):
        missing.append("Returns")
    return missing


PUBLIC = dict(_public())


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_a_public_object_documents_parameters_returns_and_an_example(name):
    obj = PUBLIC[name]
    assert not _missing(obj), f"{name} lacks {_missing(obj)}"
    if inspect.isclass(obj) and not issubclass(obj, enum.Enum):
        for method, member in _methods(obj):
            gaps = _missing(member, method=True)
            assert not gaps, f"{name}.{method} lacks {gaps}"
