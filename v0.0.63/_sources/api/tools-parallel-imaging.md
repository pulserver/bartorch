# Parallel imaging and k-space completion

Cartesian GRAPPA, split-slice GRAPPA and SPIRiT are calibrated operators in {mod}`bartorch.linop`: {obj}`~bartorch.linop.Grappa`, {obj}`~bartorch.linop.SliceGrappa` and {obj}`~bartorch.linop.SPIRiT`. Partial Fourier reconstruction is provided by {obj}`~bartorch.apps.PartialFourier`.

## Non-Cartesian gridding

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.grog` | Interpolate radial k-space onto a Cartesian grid using GROG |
| {obj}`~bartorch.tools.iGROG` | Calibrated GRAPPA interpolation of non-Cartesian samples onto a Cartesian grid |

### Result type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.GriddedSamples` | iGROG samples, grid indices, source indices and noise gains |

## Low-rank completion

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.sake` | Low-rank structured matrix completion of k-space (SAKE) |
| {obj}`~bartorch.tools.lrmatrix` | Multiscale low-rank matrix completion |
