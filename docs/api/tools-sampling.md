# Sampling and trajectory processing

Process sampling information from an acquisition before constructing an encoding operator. For coordinate conventions and non-Cartesian Fourier transforms, see {doc}`../explanations/data-layout` and {doc}`../explanations/non-cartesian`. For density compensation, see {obj}`~bartorch.estimate_density`.

## Sampling and encoding geometry

For the sampling lattice used by Cartesian GRAPPA, see {obj}`~bartorch.tools.lattice_cell`. For calibration from wave gradient trajectories, see {obj}`~bartorch.linop.wave_psf` and {obj}`~bartorch.linop.wave_calibrate`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.pattern` | Infer a sampling mask from k-space data |
| {obj}`~bartorch.tools.estdims` | Estimate image matrix dimensions from non-Cartesian coordinates |
| {obj}`~bartorch.tools.psf` | Compute the point spread function of a trajectory |
| {obj}`~bartorch.tools.wavepsf` | Construct a Wave-CAIPI point spread function in hybrid space |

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
