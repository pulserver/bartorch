# Parallel imaging and k-space completion

Estimate interpolation kernels from autocalibration data or reconstruct missing samples. For iterative SENSE, use {doc}`linop` and {doc}`optim` or {doc}`apps`.

## Cartesian GRAPPA

The sampling cell defines the acquired and missing offsets within one lattice period. `lattice_cell` infers this cell from the sampling mask; it does not generate an undersampling pattern.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.lattice_cell` | Infer the periodic sampling cell of a Cartesian mask, including CAIPI patterns |
| {obj}`~bartorch.tools.grappa_kernel` | Calibrate GRAPPA kernels for missing positions in a sampling lattice |
| {obj}`~bartorch.tools.grappa` | Interpolate missing k-space samples using calibrated GRAPPA kernels |

## Simultaneous multislice

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.slice_grappa_kernel` | Calibrate split-slice GRAPPA kernels for blipped-CAIPI multiband data |
| {obj}`~bartorch.tools.slice_grappa` | Separate slices from collapsed multiband k-space |

## SPIRiT

For an iterative formulation, use {obj}`~bartorch.linop.spirit_consistency`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.spirit_kernel` | Estimate SPIRiT self-consistency kernels from calibration data |
| {obj}`~bartorch.tools.spirit_weights` | Convert SPIRiT kernels to image-domain coil mixing weights |

## Non-Cartesian gridding

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.grog` | Interpolate radial k-space onto a Cartesian grid using GROG |
| {obj}`~bartorch.tools.igrog` | Interpolate non-Cartesian samples onto the Cartesian grid using closed-form GRAPPA kernels (iGROG) |

### Result type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.GriddedSamples` | iGROG samples, grid indices, source indices and noise gains |

## Partial Fourier and low-rank reconstruction

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.homodyne` | Homodyne reconstruction of asymmetrically sampled k-space |
| {obj}`~bartorch.tools.sake` | Low-rank structured matrix completion of k-space (SAKE) |
| {obj}`~bartorch.tools.lrmatrix` | Multiscale low-rank matrix completion |
