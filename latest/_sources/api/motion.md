# Motion estimation and correction

Navigator images provide independent pose estimates; shot-resolved reconstruction estimates or applies motion using the imaging data themselves.

## Navigator-based estimation

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.reconstruct_navigator` | Reconstruct navigator magnitude images by density-compensated adjoint NUFFT |
| {obj}`~bartorch.tools.RigidRegistration` | Estimate a rigid transform between magnitude images by multiresolution registration |
| {obj}`~bartorch.tools.RigidMotionEKF` | Filter sequential rigid pose measurements with a constant-velocity extended Kalman filter |
| {obj}`~bartorch.tools.NavigatorMotionTracker` | Estimate and filter six-degree-of-freedom motion from 2D navigator planes |

### Result type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.RigidMotionEstimate` | 2D or 3D rigid transform and its estimated covariance |

## Shot-specific encoding

{obj}`~bartorch.linop.ShotSense` represents segmented 3D Cartesian SENSE with one rigid pose per shot. The default `coil_frame="scanner"` assumes stationary receive maps and applies Fourier shears to the object. The object-fixed approximation, `coil_frame="object"`, uses a NUFFT evaluated at rotated sampling coordinates. The `posed` method constructs a linear encoding for a set of poses. See {doc}`../developer-guide/internals/encoding` for the mathematical models and normal operators.

## Shot pose estimation

Both functions accept a calibrated `ShotSense` model. A reference image of the same contrast generally improves the conditioning of pose estimation.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.estimate_rigid_motion` | Jointly estimate a reference image and relative shot poses using Gauss–Newton and conjugate gradients |
| {obj}`~bartorch.tools.estimate_shot_poses` | Estimate each shot’s pose and complex gain relative to a fixed reference image |

### Fit results

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.RigidMotionFit` | Rotations, translations, fitted image and relative data residual |
| {obj}`~bartorch.tools.ShotPoseFit` | Rotations, translations and relative data residual |
