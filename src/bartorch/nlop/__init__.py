"""Nonlinear operators, BART's own and Python-defined, composable with linear ones.

An operator maps one or more inputs to one or more outputs, as BART's
``nlop_s`` does.  ``@`` composes, :meth:`~bartorch.nlop.NonlinearOperator.partial`
fixes an input, and :meth:`~bartorch.nlop.NonlinearOperator.linearize` gives
the derivative at a point.
"""

from __future__ import annotations

from bartorch.nlop._base import NonlinearOperator
from bartorch.nlop._basic import (
    Abs,
    Add,
    Constant,
    Divide,
    Exp,
    Inverse,
    LinearCombination,
    Log,
    Multiply,
    Power,
    RootSumOfSquares,
    SmoothMagnitude,
    Sqrt,
    SumOfSquares,
    UnitPhase,
)
from bartorch.nlop._callback import TorchOperator
from bartorch.nlop._irgnm import IRGNM, IRGNMBlock, irgnm
from bartorch.nlop._mri import (
    CartesianNlinv,
    CoilSense,
    NoncartesianNlinv,
    NonlinearSense,
)
from bartorch.nlop._simulation import BlochSignalModel, SignalModel

__all__ = [
    "Abs",
    "Add",
    "BlochSignalModel",
    "CartesianNlinv",
    "CoilSense",
    "Constant",
    "Divide",
    "Exp",
    "Inverse",
    "IRGNM",
    "irgnm",
    "IRGNMBlock",
    "Log",
    "Multiply",
    "NoncartesianNlinv",
    "NonlinearOperator",
    "NonlinearSense",
    "UnitPhase",
    "Power",
    "RootSumOfSquares",
    "SignalModel",
    "SmoothMagnitude",
    "Sqrt",
    "SumOfSquares",
    "TorchOperator",
    "LinearCombination",
]
