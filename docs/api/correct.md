# Artifact and field corrections

Correct artifacts in acquired k-space or reconstructed images. Some methods provide an encoding operator for use inside an iterative reconstruction; others act directly on data or images.

## EPI ramp sampling and Nyquist ghosts

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.epi_ramp_operator` | Band-limited resampling from ramp-sampled EPI readout coordinates to a uniform grid |
| {obj}`~bartorch.tools.estimate_epi_phase` | Estimate odd–even readout phase differences from a three-line navigator |
| {obj}`~bartorch.tools.estimate_epi_echo_phase` | Estimate echo-dependent odd–even readout phase differences from a blip-free reference |
| {obj}`~bartorch.tools.correct_lines` | Reverse alternate EPI readouts and correct the odd–even phase difference |

## Multishot phase correction

Phase variations between shots can be corrected without explicitly estimating rigid poses. For rigid-motion correction, see {doc}`motion`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.shot_encoding` | Construct a MUSE encoding with shot-specific phase and sampling masks |
| {obj}`~bartorch.tools.estimate_shot_phases` | Estimate smooth shot phase maps by damped Gauss–Newton fitting to a reference image |
| {obj}`~bartorch.tools.shot_phase_basis` | Construct a Legendre polynomial basis for shot phase estimation |
| {obj}`~bartorch.tools.shot_residual` | Evaluate the data residual for specified shot phases |

## Bias field and gradient nonlinearity

Bias-field and gradient nonlinearity correction use SimpleITK.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.bias_field_correct` | Correct image intensity nonuniformity using N4 |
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
| {obj}`~bartorch.tools.fit_transfer` | Estimate a low-rank off-resonance transfer model from a spiral readout time map |
| {obj}`~bartorch.tools.deblur` | Correct off-resonance blurring in a spiral image |

### Timing and transfer types

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.ReadoutTiming` | Spiral readout time as a function of squared k-space radius |
| {obj}`~bartorch.tools.SpiralTransfer` | Low-rank off-resonance transfer model |

## Susceptibility distortion correction

PyHySCO is GPL-3.0-only and is not distributed with bartorch. Install it separately using `pip install 'bartorch[pyhysco]'`. The dependency is imported when the correction is called.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.correct_susceptibility` | Estimate and correct susceptibility distortions from reversed phase-encoding data using PyHySCO |
| {obj}`~bartorch.tools.apply_susceptibility` | Apply an estimated displacement field to another image acquired with the same geometry |

### Result type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.SusceptibilityCorrection` | Corrected image pair and estimated displacement field |
