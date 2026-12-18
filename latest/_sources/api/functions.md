# Array functions and settings

The `bartorch` namespace provides MRI transforms, k-space preprocessing and runtime configuration. These tensor functions call the embedded BART library; axis arguments are tensor indices and operations are not recorded by autograd. For differentiable operations, use {doc}`linop` and {doc}`optim`. For generic array operations, prefer PyTorch.

```{eval-rst}
.. py:module:: bartorch
.. currentmodule:: bartorch
```

## Fourier transforms

| Object | Description |
| --- | --- |
| {obj}`~bartorch.fft` | Fourier transform along axes; centred and unnormalized by default, unitary with `unitary=True` |
| {obj}`~bartorch.ifft` | Inverse of {obj}`~bartorch.fft` |
| {obj}`~bartorch.fftshift` | Cyclic shift of the zero frequency to the centre, or back |
| {obj}`~bartorch.fftmod` | Multiplication by the alternating phase relating centred and uncentred transforms |
| {obj}`~bartorch.nufft` | Non-uniform Fourier transform of an image along a trajectory |
| {obj}`~bartorch.nufft_adjoint` | Adjoint non-uniform Fourier transform, from samples to an image |
| {obj}`~bartorch.estimate_density` | Sampling density compensation weights of a trajectory (Pipe-Menon iteration) |

## K-space windows and readout

| Object | Description |
| --- | --- |
| {obj}`~bartorch.hann_window` | Radial or separable Hann window on a k-space grid |
| {obj}`~bartorch.fermi_window` | Radial or separable Fermi window on a k-space grid |
| {obj}`~bartorch.gaussian_window` | Gaussian window on a k-space grid, its width in samples |
| {obj}`~bartorch.apodize` | Multiplication of k-space by a Hann, Fermi or Gaussian window over its trailing axes |
| {obj}`~bartorch.lowpass` | Low-pass filter an image using a centred k-space window |
| {obj}`~bartorch.band_limit` | Reduce image resolution by retaining central k-space on a smaller grid |
| {obj}`~bartorch.remove_readout_oversampling` | Cropping of the readout field of view in image space |

## Wavelet transforms

| Object | Description |
| --- | --- |
| {obj}`~bartorch.fwt` | Multi-level discrete wavelet transform along axes |
| {obj}`~bartorch.iwt` | Inverse of {obj}`~bartorch.fwt` |

## Thresholding

| Object | Description |
| --- | --- |
| {obj}`~bartorch.soft_thresh` | Soft thresholding of the modulus, $x \max(1 - \lambda/\lvert x\rvert, 0)$ |
| {obj}`~bartorch.hard_thresh` | Hard thresholding, keeping entries with $\lvert x\rvert > \lambda$ |

## Reconstruction array operations

| Object | Description |
| --- | --- |
| {obj}`~bartorch.resize` | Cropping or zero padding to a shape, anchored at the centre, the front or the start |
| {obj}`~bartorch.conv` | Cyclic convolution with a kernel |
| {obj}`~bartorch.unwrap` | Unwrapping of the real part along one axis, for a given period |
| {obj}`~bartorch.casorati` | Casorati matrix of overlapping blocks |
| {obj}`~bartorch.rss` | Root sum of squares over axes |

## Interpolation

| Object | Description |
| --- | --- |
| {obj}`~bartorch.interpolate` | Sampling of an array at fractional voxel positions |

## Coil kernels

| Object | Description |
| --- | --- |
| {obj}`~bartorch.maps_to_kernels` | Convert sensitivity maps to low-frequency k-space kernels |
| {obj}`~bartorch.kernels_to_maps` | Convert k-space kernels to sensitivity maps |

## Additional array utilities

For standard tensor operations, PyTorch is generally sufficient. These convenience wrappers remain available for compatibility.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.flip` | Reversal along axes |
| {obj}`~bartorch.circshift` | Cyclic shift along axes |
| {obj}`~bartorch.median_filter` | Moving median along one axis |
| {obj}`~bartorch.moving_average` | Moving average along one axis |
| {obj}`~bartorch.normalize` | Division by the $\ell_2$ or $\ell_1$ norm over axes |
| {obj}`~bartorch.mip` | Maximum or minimum intensity projection |

## Errors

| Object | Description |
| --- | --- |
| {obj}`~bartorch.BartError` | Exception raised when a BART command or operator fails, carrying BART's message |

## Runtime settings

| Object | Description |
| --- | --- |
| {obj}`~bartorch.set_num_threads` | Threads used by BART, its FFT and FINUFFT's host transforms |
| {obj}`~bartorch.set_debug_level` | BART's verbosity |
| {obj}`~bartorch.get_debug_level` | Current verbosity |

## CUDA

| Object | Description |
| --- | --- |
| {obj}`~bartorch.cuda_available` | Whether the library was built with CUDA and a device is present |
| {obj}`~bartorch.set_cuda_streams` | Number of CUDA streams BART uses |
| {obj}`~bartorch.use_cuda_memcache` | Whether BART caches freed device memory |
| {obj}`~bartorch.empty_cuda_memcache` | Return BART's cached device memory to the driver |

## Build information

| Object | Description |
| --- | --- |
| {obj}`~bartorch.bart_version` | Version of the embedded BART |
| {obj}`~bartorch.show_config` | Report build configuration and active BLAS, LAPACK and FFT backends |
