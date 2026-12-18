"""Corrections of MRI data and images outside the reconstruction.

EPI readout corrections, the shot-to-shot phase of segmented acquisitions
(MUSE), receive-field (bias) correction, gradient
nonlinearity correction, off-resonance field maps, spatial phase unwrapping
and spiral deblurring, and
susceptibility correction from a reversed phase-encoding pair.  SimpleITK
resamples; Triton and PyHySCO (``pip install 'bartorch[pyhysco]'``) are
optional.  Each is imported by the functions that use it.
"""

from __future__ import annotations

from bartorch.tools._correct._bias import BiasFieldCorrection
from bartorch.tools._correct._epi import EpiPhaseCorrection
from bartorch.tools._correct._fieldmap import field_map_from_phase
from bartorch.tools._correct._gradunwarp import (
    CoefficientAccessor,
    GradientCoefficients,
    Gradunwarp,
)
from bartorch.tools._correct._reslice import reslice
from bartorch.tools._correct._shots import ShotPhaseModel
from bartorch.tools._correct._spiral import ReadoutTiming, SpiralTransfer
from bartorch.tools._correct._susceptibility import SusceptibilityCorrection
from bartorch.tools._correct._unwrap import laplacian_unwrap, romeo_unwrap

__all__ = [
    "BiasFieldCorrection",
    "ShotPhaseModel",
    "CoefficientAccessor",
    "GradientCoefficients",
    "Gradunwarp",
    "EpiPhaseCorrection",
    "ReadoutTiming",
    "SpiralTransfer",
    "SusceptibilityCorrection",
    "field_map_from_phase",
    "laplacian_unwrap",
    "romeo_unwrap",
    "reslice",
]
