"""BART's iterative algorithms: a function per algorithm and a block per step.

A function solves a problem, ``optim.fista(y, A, term, maxiter=30)``; a block is
one step as a torch module, which a network stacks.
"""

from __future__ import annotations

from bartorch.optim._blocks import ADMMBlock, FISTABlock, ISTBlock, PRIDUBlock
from bartorch.optim._fixed_point import FixedPoint
from bartorch.optim._functional import (
    admm,
    cg,
    cg_normal,
    fista,
    ist,
    pocs,
    pridu,
)
from bartorch.optim._linear import Tikhonov, maxeigen, mean_diagonal
from bartorch.optim._pocs import POCSBlock
from bartorch.optim._scaling import data_scaling

__all__ = [
    "ADMMBlock",
    "FISTABlock",
    "FixedPoint",
    "ISTBlock",
    "POCSBlock",
    "PRIDUBlock",
    "Tikhonov",
    "admm",
    "cg",
    "cg_normal",
    "data_scaling",
    "fista",
    "ist",
    "pocs",
    "maxeigen",
    "mean_diagonal",
    "pridu",
]
