# Sampling and trajectory processing

These functions characterize k-space sampling and correct trajectory geometry.

## Sampling and encoding geometry

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.pattern` | Infer a sampling mask from k-space data |
| {obj}`~bartorch.tools.estdims` | Estimate image matrix dimensions from non-Cartesian coordinates |
| {obj}`~bartorch.tools.psf` | Compute the point spread function of a trajectory |

## Trajectory and radial-data corrections

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.estdelay` | Estimate gradient delays from radial k-space |
| {obj}`~bartorch.tools.trajcor` | Correct radial trajectories using estimated gradient delays |
| {obj}`~bartorch.tools.rmfreq` | Remove angle-dependent frequency components from radial data |
| {obj}`~bartorch.tools.fovshift` | Shift the field of view using a linear k-space phase |

## Dynamic data sorting

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.bin` | Sort or average measurements by bin labels, including respiratory or cardiac phase |
| {obj}`~bartorch.tools.ssa` | Singular spectrum analysis (SSA-FARY) of a time series |
