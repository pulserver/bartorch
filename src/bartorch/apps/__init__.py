"""BART's reconstruction pipelines, assembled from this package.

An app is what a BART application does, written against :mod:`bartorch.linop`,
:mod:`bartorch.optim` and :mod:`bartorch.priors` rather than by running the
command.  It takes tensors and Python arguments instead of a string of flags,
and it returns the bits the command returns: the work around the solve is the
command's own -- the sampling pattern, the modulation, the scaling it
estimates -- so an app is a re-expression of the application and not an
arithmetic that agrees with it.

:mod:`bartorch.cli` wraps these back up in BART's own command line.
"""

from __future__ import annotations

from bartorch.apps._calibration import nlinv_maps
from bartorch.apps._moba import moba
from bartorch.apps._mobafit import mobafit
from bartorch.apps._nlinv_pics import nlinv_pics
from bartorch.apps._partial_fourier import (
    partial_fourier,
    partial_fourier_acquired,
    partial_fourier_merge,
    partial_fourier_phase,
    partial_fourier_pocs,
    partial_fourier_range,
)
from bartorch.apps._pics import pics
from bartorch.apps._pocsense import pocsense
from bartorch.apps._unfold import SenseUnfolding

__all__ = [
    "SenseUnfolding",
    "moba",
    "mobafit",
    "nlinv_maps",
    "nlinv_pics",
    "partial_fourier",
    "partial_fourier_acquired",
    "partial_fourier_merge",
    "partial_fourier_phase",
    "partial_fourier_pocs",
    "partial_fourier_range",
    "pics",
    "pocsense",
]
