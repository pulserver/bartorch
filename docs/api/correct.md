# Corrections

`bartorch.correct` holds corrections applied to data or images outside the
reconstruction, with no BART command behind them: EPI readout and shot phase,
receive field, gradient nonlinearity, field maps, phase unwrapping, spiral
deblurring and susceptibility distortion.

```{eval-rst}
.. py:module:: bartorch.correct
.. currentmodule:: bartorch.correct
```

Corrections applied to data or images outside the reconstruction.  Bias field
and gradient nonlinearity correction resample with SimpleITK, and spiral deblurring uses Triton on a
CUDA device when it is installed.  Susceptibility correction runs PyHySCO,
which is GPL-3.0-only, is not distributed with bartorch and is imported only
when {obj}`~bartorch.correct.correct_susceptibility` is called
(`pip install 'bartorch[pyhysco]'`).

| Object | Description |
| --- | --- |
| {obj}`~bartorch.correct.epi_ramp_operator` | Band-limited resampling of a ramp-sampled EPI readout onto a uniform grid |
| {obj}`~bartorch.correct.estimate_epi_phase` | Odd/even phase of an EPI readout, fitted to a three-line navigator |
| {obj}`~bartorch.correct.estimate_epi_echo_phase` | Odd/even phase of every echo of an EPI train, fitted to a blip-free reference train |
| {obj}`~bartorch.correct.correct_lines` | Reversal of EPI lines into forward readout order, with the odd/even phase removed |
| {obj}`~bartorch.correct.shot_encoding` | MUSE encoding of a segmented acquisition, each shot's lines read from the image times that shot's phase |
| {obj}`~bartorch.correct.shot_phase_basis` | Legendre products per partition that a shot's phase is fitted on |
| {obj}`~bartorch.correct.estimate_shot_phases` | Smooth phase each shot of a segmented acquisition adds, fitted by damped Gauss-Newton against an image |
| {obj}`~bartorch.correct.shot_residual` | Data residual of an image under given shot phases |
| {obj}`~bartorch.correct.bias_field_correct` | Receive-field (bias) correction by N4 |
| {obj}`~bartorch.correct.reslice` | Resampling of an image onto another prescription's grid from header geometry |
| {obj}`~bartorch.correct.GradientCoefficients` | Spherical-harmonic coefficient table of a gradient coil |
| {obj}`~bartorch.correct.CoefficientAccessor` | Protocol for a coefficient table that is not a file |
| {obj}`~bartorch.correct.Gradunwarp` | Gradient nonlinearity correction of images from a coefficient table |
| {obj}`~bartorch.correct.field_map_from_phase` | Off-resonance field map from the phase of single-echo coil images |
| {obj}`~bartorch.correct.laplacian_unwrap` | Spatial phase unwrapping by the Laplacian method |
| {obj}`~bartorch.correct.romeo_unwrap` | Spatial phase unwrapping by ROMEO's quality-guided region growing, with its reliability |
| {obj}`~bartorch.correct.ReadoutTiming` | Readout time of a spiral arm as a function of k-space radius |
| {obj}`~bartorch.correct.SpiralTransfer` | Low-rank factorization of the off-resonance transfer of a spiral readout |
| {obj}`~bartorch.correct.fit_transfer` | Fit of a {obj}`~bartorch.correct.SpiralTransfer` to a readout's time map |
| {obj}`~bartorch.correct.deblur` | Off-resonance deblurring of a spiral image |
| {obj}`~bartorch.correct.correct_susceptibility` | Susceptibility distortion correction from a reversed phase-encoding pair, by PyHySCO |
| {obj}`~bartorch.correct.apply_susceptibility` | An image corrected with a known displacement field, by PyHySCO's model, so one field estimated per slice serves every image of it |
| {obj}`~bartorch.correct.SusceptibilityCorrection` | Corrected pair and displacement field from {obj}`~bartorch.correct.correct_susceptibility` |

