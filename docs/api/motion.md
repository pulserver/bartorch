# Rigid motion

`bartorch.motion` estimates rigid head motion, from navigators and between the
shots of a segmented acquisition, and builds the encodings that carry it.

```{eval-rst}
.. py:module:: bartorch.motion
.. currentmodule:: bartorch.motion
```

## From navigators

Plane reconstruction by the non-uniform transform of this package, rigid
registration by SimpleITK, and a
constant-velocity extended Kalman filter over the registered poses.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.motion.reconstruct_navigator` | Magnitude images of a navigator's planes by density-compensated adjoint NUFFT |
| {obj}`~bartorch.motion.RigidRegistration` | Multi-resolution rigid registration of magnitude images |
| {obj}`~bartorch.motion.RigidMotionEstimate` | 2D or 3D rigid transform with its covariance |
| {obj}`~bartorch.motion.RigidMotionEKF` | Constant-velocity extended Kalman filter over registered rigid poses |
| {obj}`~bartorch.motion.NavigatorMotionTracker` | Six-degree-of-freedom pose from a navigator's 2D planes, filtered over time |

## Between shots

The shots of a segmented 3D Cartesian acquisition, each read with the object
in its own rigid pose, two encodings of them, and those poses fitted to the
data against an image.  `rigid_encoding` moves the coil sensitivities with the
object and reads the shots' samples through the non-uniform transform; its
normal is that of the transform over every shot's samples, the shifts
cancelling in it.  `toeplitz=True` applies it as a convolution with their
point spread function, and `toeplitz=None` does so where the octet Toeplitz
kernels apply it; the transforms are the default, since only a solve that
iterates the normal pays back the function's build.  With the kernels the
function is made once for a set of poses, and the transforms are planned at
the function's accuracy so that a solve's right-hand side matches its normal.
The pose fits chain its two transforms.  `ShotSense`
keeps the sensitivities fixed, as a receive array fixed to the scanner does,
and moves the image by Fourier shears ({obj}`~bartorch.linop.RigidTransform`):
what does not change from volume to volume is built once, and each volume's
poses are added by `ShotSense.posed`.  Each shot is transformed along `y` onto
its own rows only, so its normal costs in proportion to the rows it reads.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.motion.rigid_encoding` | SENSE encoding of a segmented 3D acquisition whose shots each see the object in its own rigid pose |
| {obj}`~bartorch.motion.ShotSense` | The same with the sensitivities fixed, built once at rest and posed volume by volume by `posed` |
| {obj}`~bartorch.motion.estimate_rigid_motion` | Rigid pose of each shot relative to the first, fitted by Levenberg-Marquardt with a closed-form Jacobian |
| {obj}`~bartorch.motion.estimate_shot_poses` | Rigid pose of each shot against a reference image, fitted shot by shot with a closed-form Jacobian |
| {obj}`~bartorch.motion.RigidMotionFit` | What `estimate_rigid_motion` returns: rotations, shifts, the fitted image and its residual |
| {obj}`~bartorch.motion.ShotPoseFit` | What `estimate_shot_poses` returns: rotations, shifts and the residual |
