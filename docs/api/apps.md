# Reconstruction pipelines

`bartorch.apps` implements selected BART reconstruction pipelines with Python preprocessing (sampling patterns, Fourier modulation and data scaling), {mod}`bartorch.linop` encodings and solvers from {mod}`bartorch.optim` or {mod}`bartorch.nlop`. The CLI uses these pipelines when all supplied arguments can be translated; otherwise it executes the BART command directly. See {doc}`../explanations/execution-model`.

```{eval-rst}
.. py:module:: bartorch.apps
.. currentmodule:: bartorch.apps
```

| Object | BART command | Relation to the command |
| --- | --- | --- |
| {obj}`~bartorch.apps.pics` | `pics` | Matches supported BART Cartesian configurations bitwise in reference tests; non-Cartesian comparisons allow numerical differences |
| {obj}`~bartorch.apps.nlinv_pics` | `nlinv`, `pics`, `homodyne` | {obj}`~bartorch.apps.nlinv_maps`, then a wavelet `pics` solve, then, for Cartesian k-space only, {obj}`~bartorch.apps.partial_fourier`; Cartesian or along a trajectory |
| {obj}`~bartorch.apps.nlinv_maps` | `nlinv` | One set of coil sensitivity maps from `nlinv -m 1` on a grid of the low-resolution centre of k-space, zero-filled to the image grid and normalized to unit root sum of squares, with `nlinv --phase-pole` on request; Cartesian or along a two- or three-dimensional trajectory |
| {obj}`~bartorch.apps.PartialFourier` | `homodyne` | Mask-bound phase estimation and partial Fourier completion |
| {obj}`~bartorch.apps.partial_fourier` | `homodyne` | `homodyne -I -C` along each axis acquired on one side of k-space only, the side and the acquired fraction read from the sampling mask; or, with `method="pocs"`, POCS completion against a phase estimate or a given phase |
| {obj}`~bartorch.apps.partial_fourier_range` | none | The acquired range of a partial-Fourier axis, read from the sampling mask |
| {obj}`~bartorch.apps.partial_fourier_phase` | none | Low-resolution homodyne phase estimate from the conjugate-symmetric acquired region of k-space |
| {obj}`~bartorch.apps.pocsense` | none | POCSENSE reconstruction using BART's `pocs` iteration |
| {obj}`~bartorch.apps.SenseUnfolding` | none | Tikhonov-regularised Cartesian SENSE on a periodic sampling lattice, inverted once per aliasing set: the converged `pics -l2` CG solution as one adjoint and a batched matrix product |
| {obj}`~bartorch.apps.mobafit` | `mobafit` | Per-voxel Levenberg-Marquardt over a BlochSim model; returns named parameter maps in physical units |
| {obj}`~bartorch.apps.moba` | `moba` | Gauss-Newton optimization with a BlochSim signal model in the encoding, using known or jointly estimated Sobolev-weighted coil sensitivities; returns a dictionary of named parameter maps (optionally including estimated sensitivities) |
