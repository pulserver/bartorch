# Coil calibration and noise processing

Coil sensitivity estimation, channel compression and noise whitening are distinct preprocessing operations. Coil maps are used by SENSE encodings; compression and whitening must be applied consistently to data and maps.

## Sensitivity estimation

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.ecalib` | ESPIRiT sensitivity estimation from autocalibration data |
| {obj}`~bartorch.tools.caldir` | Direct sensitivity estimation from central k-space |
| {obj}`~bartorch.tools.nlinv` | Joint image and sensitivity estimation by nonlinear inversion |
| {obj}`~bartorch.tools.ncalib` | Non-Cartesian sensitivity estimation by nonlinear inversion (ENLIVE) |

## Coil compression

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.CoilCompression` | Calibrated SVD, ESPIRiT and geometric virtual coils, including application to streamed readouts |
| {obj}`~bartorch.tools.ROViR` | Region-optimized virtual coil compression |

## Noise characterization

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.NoiseWhitening` | Calibrate a noise covariance transform and apply it to data and maps |
| {obj}`~bartorch.tools.estvar` | Estimate white Gaussian noise variance from k-space |

## Advanced sensitivity calibration

Intermediate stages of sensitivity estimation. For standard ESPIRiT calibration, use `ecalib`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.calmat` | Construct the calibration matrix from central k-space |
| {obj}`~bartorch.tools.ecaltwo` | Second stage of ESPIRiT calibration |
| {obj}`~bartorch.tools.walsh` | Estimate packed coil covariance for eigenvector-based map estimation |
| {obj}`~bartorch.tools.phasepole` | Detect phase poles in sensitivity maps |
