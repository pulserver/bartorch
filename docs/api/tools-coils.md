# Coil calibration and noise processing

Coil sensitivity estimation, channel compression and noise covariance estimation are distinct preprocessing operations. Coil maps are used by SENSE encodings; compression and whitening must be applied consistently to data and maps.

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
| {obj}`~bartorch.tools.cc` | Estimate an SVD, geometric or ESPIRiT coil-compression matrix, or compress data directly |
| {obj}`~bartorch.tools.ccapply` | Apply a coil-compression matrix |
| {obj}`~bartorch.tools.ccapply_readout` | Apply an SVD compression matrix to a streamed readout |
| {obj}`~bartorch.tools.ccregrid` | Interpolate and reorthonormalize geometric compression matrices on a new readout grid |
| {obj}`~bartorch.tools.rovir` | Region-optimized virtual coil compression |
| {obj}`~bartorch.tools.rovir_fov` | Region-optimized virtual coils from non-Cartesian samples, followed by SVD compression |

## Noise characterization

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.whiten` | Prewhiten data using noise-only measurements; optionally return the whitening matrix and covariance |
| {obj}`~bartorch.tools.estvar` | Estimate white Gaussian noise variance from k-space |

## Advanced sensitivity calibration

These routines expose intermediate calibration stages. For standard ESPIRiT calibration, use `ecalib`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.calmat` | Construct the calibration matrix from central k-space |
| {obj}`~bartorch.tools.ecaltwo` | Second stage of ESPIRiT calibration |
| {obj}`~bartorch.tools.walsh` | Estimate packed coil covariance for eigenvector-based map estimation |
| {obj}`~bartorch.tools.phasepole` | Detect phase poles in sensitivity maps |
