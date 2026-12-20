# Artifact and field corrections

Correct artifacts in acquired k-space or reconstructed images. Some methods provide an encoding operator for iterative reconstruction; others act directly on data or images.

## EPI ramp sampling and Nyquist ghosts

Ramp-sampled readout resampling is provided by {obj}`~bartorch.linop.RampResampling`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.EpiPhaseCorrection` | Calibrate and apply EPI odd–even phase correction |

## Multishot phase correction

For rigid-motion correction, see {doc}`motion`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.ShotPhaseModel` | Fit smooth shot phase maps and construct a shot-specific encoding |

## Bias field and gradient nonlinearity

Bias-field and gradient nonlinearity correction use SimpleITK.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.BiasFieldCorrection` | Estimate and correct a multiplicative field using N4 |
| {obj}`~bartorch.tools.Gradunwarp` | Construct and apply a gradient nonlinearity correction based on spherical-harmonic coefficients |

### Gradient coefficient types

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.GradientCoefficients` | Spherical-harmonic coefficients describing the gradient coils |
| {obj}`~bartorch.tools.CoefficientAccessor` | Protocol for retrieving gradient coefficients from a non-file source |

## Field mapping and phase unwrapping

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.field_map_from_phase` | Estimate off-resonance from the phase of single-echo coil images |
| {obj}`~bartorch.tools.laplacian_unwrap` | Laplacian phase unwrapping |
| {obj}`~bartorch.tools.romeo_unwrap` | ROMEO quality-guided spatial phase unwrapping with reliability information |

## Spiral off-resonance correction

Spiral deblurring can use Triton on CUDA when available.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.SpiralTransfer` | Fit and apply a low-rank off-resonance transfer model |

### Timing type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.ReadoutTiming` | Spiral readout time as a function of squared k-space radius |

## Susceptibility distortion correction

PyHySCO is GPL-3.0-only and is not distributed with bartorch. Install it separately using `pip install 'bartorch[pyhysco]'`. The dependency is imported when the correction is constructed.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.SusceptibilityCorrection` | Estimate displacement from a reversed phase-encoding pair and apply the fitted correction |
