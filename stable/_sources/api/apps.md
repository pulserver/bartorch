# Reconstruction pipelines

`bartorch.apps` implements selected BART reconstruction pipelines with Python preprocessing (sampling patterns, Fourier modulation and data scaling), {mod}`bartorch.linop` encodings and solvers from {mod}`bartorch.optim` or {mod}`bartorch.nlop`. The CLI uses these pipelines when all supplied arguments can be translated; otherwise it executes the BART command directly. See {doc}`../explanations/execution-model`.

```{eval-rst}
.. py:module:: bartorch.apps
.. currentmodule:: bartorch.apps
```

## Linear reconstruction and sensitivity estimation

| Object | BART command | Implementation |
| --- | --- | --- |
| {obj}`~bartorch.apps.pics` | `pics` | Supported Cartesian cases match BART bitwise in reference tests; non-Cartesian cases are compared within numerical tolerances. |
| {obj}`~bartorch.apps.nlinv_pics` | `nlinv`, `pics`, `homodyne` | Sensitivity estimation with {obj}`~bartorch.apps.nlinv_maps` followed by wavelet-regularized reconstruction; optional {obj}`~bartorch.apps.partial_fourier` for Cartesian data only. Supports Cartesian and non-Cartesian data. |
| {obj}`~bartorch.apps.nlinv_maps` | `nlinv` | Estimate one set of sensitivities from central k-space (`nlinv -m 1`), zero-fill to the image grid and normalize to unit RSS. Optional phase pole; Cartesian or 2D/3D non-Cartesian data. |
| {obj}`~bartorch.apps.pocsense` | none | POCSENSE reconstruction using BART's `pocs` iteration |
| {obj}`~bartorch.apps.SenseUnfolding` | none | Direct Tikhonov-regularized Cartesian SENSE on a periodic lattice. Precomputed inverses for each aliasing group yield the converged `pics -l2` solution using an adjoint and batched matrix multiplication. |

## Partial Fourier

| Object | BART command | Implementation |
| --- | --- | --- |
| {obj}`~bartorch.apps.PartialFourier` | `homodyne` | Phase estimation and partial Fourier completion using a fixed sampling mask. |
| {obj}`~bartorch.apps.partial_fourier` | `homodyne` | Homodyne (`-I -C`) or POCS (`method="pocs"`) completion. The sampling mask determines the partial Fourier axes, acquired sides and fractions; POCS accepts an estimated or supplied phase. |

## Quantitative MRI

| Object | BART command | Implementation |
| --- | --- | --- |
| {obj}`~bartorch.apps.mobafit` | `mobafit` | Voxelwise Levenberg–Marquardt fitting of a BlochSim signal model; returns named parameter maps in physical units. |
| {obj}`~bartorch.apps.moba` | `moba` | Gauss-Newton optimization with a BlochSim signal model in the encoding, using known or jointly estimated Sobolev-weighted coil sensitivities; returns a dictionary of named parameter maps (optionally including estimated sensitivities) |
