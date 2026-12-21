# File I/O

`bartorch.io` supports BART CFL, ISMRMRD raw data, DICOM and NIfTI. MRD and image readers return tensors in the layouts documented in {doc}`../explanations/data-layout`, together with format-specific metadata. Image affines have shape `(4, 4)` and map voxel indices `(x, y, z)` (reverse of the last three tensor axes) to RAS coordinates in millimetres. Writers accept the same convention.

CFL readers and writers use NumPy arrays in BART's dimension order; `array.T` reverses the order to match a C-order tensor.

```{eval-rst}
.. py:module:: bartorch.io
.. currentmodule:: bartorch.io
```

## Raw MRI data (ISMRMRD)

| Object | Description |
| --- | --- |
| {obj}`~bartorch.io.read_mrd` | Read an encoding space from an ISMRMRD file, including k-space, sampling, trajectory, noise and affine |
| {obj}`~bartorch.io.read_mrd_stream` | Read an encoding space from an ISMRMRD acquisition stream |

### Result type

| Object | Description |
| --- | --- |
| {obj}`~bartorch.io.MrdRaw` | Raw data and metadata: masks, trajectory, noise, axis names, affine, header and readout table |

## DICOM and NIfTI images

| Object | Description |
| --- | --- |
| {obj}`~bartorch.io.read_dicom` | Read DICOM MR series into images sorted by contrast and slice, with timings and affine |
| {obj}`~bartorch.io.read_nifti` | Read NIfTI images and BIDS sidecars, including timings and affine |
| {obj}`~bartorch.io.read_series` | Read a DICOM or NIfTI series as a complex image from magnitude/phase or real/imaginary data |
| {obj}`~bartorch.io.to_dicom` | Convert a real image and affine to DICOM MR datasets |
| {obj}`~bartorch.io.write_dicom` | Write a real image and affine as a DICOM MR series |
| {obj}`~bartorch.io.write_nifti` | Write an image and affine to NIfTI, with timings in a BIDS sidecar |

### Result and metadata types

| Object | Description |
| --- | --- |
| {obj}`~bartorch.io.Images` | Image, affine, contrast timings and header |
| {obj}`~bartorch.io.Series` | Complex image, affine, acquisition metadata and source header |
| {obj}`~bartorch.io.Acquisition` | Acquisition timings, voxel size, main-field direction in voxel coordinates, field strength, vendor, body part and phase scaling |

## BART CFL files

| Object | Description |
| --- | --- |
| {obj}`~bartorch.io.readcfl` | Read `name.hdr` and `name.cfl` into a NumPy array in BART's dimension order |
| {obj}`~bartorch.io.writecfl` | Write a NumPy array in BART's dimension order as `name.hdr` and `name.cfl` |

DICOM vendors differ in how they store the real and imaginary components or the magnitude and phase of a complex image. Siemens commonly uses separate magnitude and phase series; GE and Philips may store them in the same series. Enhanced multiframe objects can identify the component of each frame. `read_series` identifies components from standard and private DICOM tags and converts stored phase values to radians. For images with a custom phase scaling, specify `phase_range=`; a warning is emitted if the observed values do not span the specified range.

{doc}`../auto_examples/08-workflows/03-maps-from-scanner-images` reads a
multi-echo series from DICOM, fits a $T_2$ map to it and writes the map back.
