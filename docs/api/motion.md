# Motion estimation and correction

Select the method according to the available measurements: navigator images provide independent pose estimates, whereas shot-resolved reconstruction estimates or applies motion using the imaging data themselves.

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

Segmented 3D Cartesian acquisitions can be modeled with a separate rigid pose for each shot. The two encoding models differ in their treatment of receive sensitivities. `ShotSense` is appropriate when the receive array is fixed in scanner coordinates; `rigid_encoding` approximates the sensitivity profiles as moving with the object. See {doc}`../developer-guide/internals/encoding` for the mathematical models and normal operators.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.rigid_encoding` | Return a NUFFT-based SENSE operator assuming coil sensitivity maps move with the object |
| {obj}`~bartorch.tools.ShotSense` | Construct a SENSE encoding with scanner-fixed coil maps; use `posed` to apply the poses for each volume |

## Shot pose estimation

Both fitting functions support the fixed-coil model through `fixed_coils=True`. Choose `estimate_shot_poses` when a suitable reference image of the same contrast is available; otherwise joint image and pose estimation is possible, but more poorly conditioned.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.estimate_rigid_motion` | Jointly estimate a reference image and relative shot poses using Gauss–Newton and conjugate gradients |
| {obj}`~bartorch.tools.estimate_shot_poses` | Estimate each shot's pose and complex gain relative to a fixed reference image |

### Fit results

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.RigidMotionFit` | Rotations, translations, fitted image and relative data residual |
| {obj}`~bartorch.tools.ShotPoseFit` | Rotations, translations and relative data residual |
