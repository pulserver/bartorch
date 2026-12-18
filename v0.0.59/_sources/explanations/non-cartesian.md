# Non-Cartesian transform

```{admonition} TL;DR
:class: tldr

- The NUFFT replaces the FFT in the encoding; its adjoint is not its inverse, and density compensation corrects nonuniform sampling density in an adjoint reconstruction.
- The discrete Fourier normal operator is a Toeplitz convolution, evaluated by FFT on an extended grid.
```

Non-Cartesian acquisitions sample Fourier coefficients at locations that generally do not coincide with a Cartesian grid. In the MRI encoding model, the NUFFT replaces the FFT to evaluate the discrete Fourier transform at these locations. Its adjoint accumulates samples onto an image grid but is not, in general, an inverse. These operations are available through {class}`~bartorch.linop.NUFFT` and {class}`~bartorch.linop.NoncartesianSense`, and in reconstructions using a trajectory.

```{image} ../_static/figures/nufft-accuracy.svg
:class: plot
:alt: Left, the point spread function of 32 radial spokes on a 128 grid in log magnitude, a central peak with radial streaks. Right, the relative error of the forward transform of a 64 by 64 phantom on 48 spokes against the explicit sum, falling with the tolerance at oversampling 1.25 and 2, with BART's gridder as a horizontal line
:width: 100%
```

The figure is computed with bartorch by `scripts/figures/nufft.py`. Left, the
point spread function of an undersampled radial trajectory: a central peak,
and streaks beyond the radius the spokes sample at the Nyquist rate. Right,
the error of the forward transform follows the tolerance down to
single-precision round-off, at either oversampling; BART's own gridder is
drawn for comparison.

## Sampling off the grid

For each non-Cartesian sample the exact discrete transform evaluates a sum over all image voxels. Its computational cost is proportional to the product of the number of voxels and samples. A NUFFT approximates the sum using an FFT on an oversampled grid and local interpolation, reducing the cost sufficiently for iterative reconstruction. Non-Cartesian trajectories can provide different sampling efficiency, motion sensitivity and echo-time constraints than Cartesian acquisitions; these properties depend on the sequence and trajectory design.

Non-uniform sampling density also changes the contribution of individual samples to the adjoint, as discussed below.

## Spreading, FFT and deapodization

For an image $x$ of $N$ voxels and sample positions $k_j$ in grid units
(multiples of $1/\mathrm{FOV}$, from $-n/2$ to $n/2$),

$$
y_j = \frac{1}{\sqrt{N}} \sum_{m} x_m \exp\!\Big(-2\pi i \sum_d \frac{k_{j,d}\, m_d}{n_d}\Big),
$$

with $m$ the voxel index about the image centre. This is FINUFFT's type-2
transform; the adjoint is its type-1 transform with the positive exponent. The
forward transform divides the image by the Fourier transform of the kernel
(deapodization), zero-pads it to a grid oversampled by $\sigma$, applies an FFT
and interpolates onto the samples with the kernel; the adjoint spreads the
samples onto that grid, applies the inverse FFT, crops and
deapodizes.[^finufft] FINUFFT chooses the kernel width from the tolerance and
$\sigma$, so `-w` is carried across as the tolerance that gives that width.
cuFINUFFT accepts $\sigma = 2$ and $\sigma = 1.25$ only. A $k_z$ that is zero
throughout makes the transform two-dimensional.

## Density compensation

The adjoint is not an inverse: it adds every sample onto the grid, so densely
sampled regions are weighted more, and a radial adjoint is blurred by the
$1/\lvert k \rvert$ density. Weights $d_j \approx 1/\rho(k_j)$ from
{func}`~bartorch.estimate_density`, the fixed-point iteration of Pipe and
Menon,[^pipe] equalize it for a gridding reconstruction. Iterative least-squares or regularized reconstruction need not use density compensation: the forward model already represents the sampling positions. Density compensation may be used for initialization or preconditioning. When used as a data weight in the objective, the operator applies $w_j$ on the forward pass and its conjugate on the adjoint, so its normal contains $\lvert w_j \rvert^2$. For weighted least squares with weights $d_j$, multiply both the predicted and measured samples by $\sqrt{d_j}$.

## Toeplitz normal

The transform's normal operator is a convolution with the point spread function

$$
h(m) = \frac{1}{N} \sum_j \lvert w_j \rvert^2 \exp\!\Big(2\pi i \sum_d \frac{k_{j,d}\, m_d}{n_d}\Big),
$$

Where:

- $h(m)$ is the point spread function at integer displacement $m$ (in voxels).
- $N$ is the number of image voxels, $n_d$ the image size along axis $d$.
- $w_j$ is the weight of sample $j$ and $k_{j,d}$ its position along axis $d$ in cycles per image.

The displacement kernel has support from $-(n_d-1)$ to $n_d-1$. The Toeplitz product can be computed without circular wrap-around on a grid doubled along each axis (up to numerical transform accuracy): zero-pad, FFT, multiply by the transfer function, inverse FFT,
crop.[^fessler] FINUFFT computes $h$ as an adjoint transform of
$\lvert w_j \rvert^2$, and BART stores and multiplies its transfer function in
whichever form `--nufft-conf` selects. `toeplitz=False`, or
`pics --no-toeplitz`, applies the forward and adjoint transforms instead. The
storage forms and the compressed function's mask are in
{doc}`../developer-guide/internals/nufft`.

## Samples on the grid

Samples assigned to integer grid locations beforehand (for example by GROG) can be reconstructed using an FFT encoding on that grid. {func}`~bartorch.linop.CartesianSense` takes them as
`positions` with one index more than the phase encodes, `(z, y, x)` in 3D,
and a weight per sample: its square root of the density compensation, say.
Integer positions make $h$ periodic over the image itself, so the normal is a
per-voxel kernel between FFTs on the image grid, not the doubled one. The
kernel, $\sum_t \lvert w \rvert^2 \overline{\Phi[a', t]}\,\Phi[a, t]$ over
each place's samples, is summed straight from the samples and kept only at the
places they reach; on a card it runs through the same cuFFT callbacks, coil
kernels and coil slabs as the Cartesian normal.

Sensitivity-map errors, such as those caused by inadequate calibration or motion relative to the coils, can propagate to the reconstructed image.

:::{note}
- {doc}`../api/linop`: {class}`~bartorch.linop.NUFFT` and {class}`~bartorch.linop.NoncartesianSense`.
:::

:::{tip}
- {doc}`../auto_examples/04-non-cartesian/01-trajectories-and-transforms`: radial and spiral trajectories, the NUFFT, density compensation and the point spread function.
- {doc}`../auto_examples/04-non-cartesian/02-radial-sense`: golden-angle radial SENSE with coil sensitivities estimated from the radial data.
- {doc}`../auto_examples/08-workflows/01-dynamic-golden-angle`: a golden-angle series cut into frames after the acquisition and reconstructed jointly.
:::

## References

[^finufft]: Barnett AH, Magland J, af Klinteberg L. A parallel nonuniform fast Fourier transform library based on an "exponential of semicircle" kernel. *SIAM J Sci Comput* 41(5):C479–C504 (2019). [doi:10.1137/18M120885X](https://doi.org/10.1137/18M120885X)

[^pipe]: Pipe JG, Menon P. Sampling density compensation in MRI: rationale and an iterative numerical solution. *Magn Reson Med* 41(1):179–186 (1999). [doi:10.1002/(SICI)1522-2594(199901)41:1\<179::AID-MRM25\>3.0.CO;2-V](https://doi.org/10.1002/(SICI)1522-2594(199901)41:1%3C179::AID-MRM25%3E3.0.CO;2-V)

[^fessler]: Fessler JA, Lee S, Olafsson VT, Shi HR, Noll DC. Toeplitz-based iterative image reconstruction for MRI with correction for magnetic field inhomogeneity. *IEEE Trans Signal Process* 53(9):3393–3402 (2005). [doi:10.1109/TSP.2005.853152](https://doi.org/10.1109/TSP.2005.853152)
