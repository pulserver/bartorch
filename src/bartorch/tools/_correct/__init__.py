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

from bartorch.tools._correct._bias import BiasFieldCorrection, bias_field_correct
from bartorch.tools._correct._epi import (
    EpiPhaseCorrection,
    correct_lines,
    epi_ramp_operator,
    estimate_epi_echo_phase,
    estimate_epi_phase,
)
from bartorch.tools._correct._fieldmap import field_map_from_phase
from bartorch.tools._correct._gradunwarp import (
    CoefficientAccessor,
    GradientCoefficients,
    Gradunwarp,
)
from bartorch.tools._correct._reslice import reslice
from bartorch.tools._correct._shots import (
    ShotPhaseModel,
    estimate_shot_phases,
    shot_encoding,
    shot_phase_basis,
    shot_residual,
)
from bartorch.tools._correct._spiral import ReadoutTiming, SpiralTransfer, deblur, fit_transfer
from bartorch.tools._correct._susceptibility import (
    SusceptibilityCorrection,
    apply_susceptibility,
    correct_susceptibility,
)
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
    "apply_susceptibility",
    "bias_field_correct",
    "correct_lines",
    "correct_susceptibility",
    "deblur",
    "epi_ramp_operator",
    "estimate_epi_echo_phase",
    "estimate_epi_phase",
    "estimate_shot_phases",
    "field_map_from_phase",
    "fit_transfer",
    "laplacian_unwrap",
    "romeo_unwrap",
    "reslice",
    "shot_encoding",
    "shot_phase_basis",
    "shot_residual",
]
