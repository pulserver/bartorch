# Non-Cartesian transform

A radial, spiral or other non-Cartesian readout samples k-space off the grid,
so its Fourier transform is a non-uniform FFT (NUFFT) rather than an FFT. It
runs in {class}`~bartorch.linop.NUFFT` and
{class}`~bartorch.linop.NoncartesianSense`, and inside `nufft`, `pics`, `nlinv`
and `moba` whenever a trajectory is passed.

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

A Cartesian acquisition samples k-space on a regular grid, so an FFT relates the
samples to the image. A radial, spiral or other readout follows a curve through
k-space that the gradients trace, and its samples lie between grid points. Such
trajectories cover k-space efficiently, tolerate motion better and allow short
echo times, but the FFT no longer applies. The exact transform is a sum over
every voxel for every sample, with a cost of the number of voxels times the
number of samples. The NUFFT approximates it to a chosen tolerance at the cost
of an oversampled FFT plus a local interpolation per sample, which is what makes
iterative reconstruction of non-Cartesian data practical. The transform of
samples back to an image has a further difficulty, treated under density
compensation: a trajectory samples some regions of k-space more densely than
others.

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
Menon,[^pipe] equalize it for a gridding reconstruction. A regularized
reconstruction needs none; weights passed to the operator multiply the samples
on the forward pass and their conjugate on the adjoint, so the normal is built
over $\lvert w_j \rvert^2$.

## Toeplitz normal

The transform's normal operator is a convolution with the point spread function

$$
h(m) = \frac{1}{N} \sum_j \lvert w_j \rvert^2 \exp\!\Big(2\pi i \sum_d \frac{k_{j,d}\, m_d}{n_d}\Big),
$$

whose support spans twice the image. It is applied exactly on a grid doubled
along each axis: zero-pad, FFT, multiply by the transfer function, inverse FFT,
crop.[^fessler] FINUFFT computes $h$ as an adjoint transform of
$\lvert w_j \rvert^2$, and BART stores and multiplies its transfer function in
whichever form `--nufft-conf` selects. `toeplitz=False`, or
`pics --no-toeplitz`, applies the forward and adjoint transforms instead. The
storage forms and the compressed function's mask are in
{doc}`../developer-guide/internals/nufft`.

On a card, in a build with MathDx, a scalar function kept whole on a grid the
pair kernels do not take, unequal axes included, is convolved whole by the
octet kernels: each axis is zero-filled to the shortest compiled length of at
least twice its own less one, and $h$ is computed there once, in double
precision, from the samples. Computed in single precision, from positions
rounded to floats, a function a few hundred points along an axis comes no
closer to $h$ than $10^{-4}$ however small the tolerance; in double precision
the normal is within a few $10^{-7}$ of the double-precision one, the rounding
of its single-precision convolution. Other functions are convolved one set of
frequencies at a time, or two at a time by the pair kernels on a cubic grid.

A normal more accurate than the transforms is not the normal of the operator
whose adjoint makes a solve's right-hand side $A^H y$. Conjugate gradients
amplify the difference: a posed rigid encoding solved through the octet normal
with its transforms at the default tolerance lands more than an order of
magnitude further from the accurate solve than the same solve through the
transforms' own normal. {func}`~bartorch.tools.rigid_encoding` therefore plans
its transforms at `TOEPLITZ_TOLERANCE` when the octet kernels apply its normal.

## Samples on the grid

Samples moved onto the grid beforehand, by GROG-type gridding for example,
need no NUFFT. {func}`~bartorch.linop.CartesianSense` takes them as
`positions` with one index more than the phase encodes, `(z, y, x)` in 3D,
and a weight per sample: its square root of the density compensation, say.
Integer positions make $h$ periodic over the image itself, so the normal is a
per-voxel kernel between FFTs on the image grid, not the doubled one. The
kernel, $\sum_t \lvert w \rvert^2 \overline{\Phi[a', t]}\,\Phi[a, t]$ over
each place's samples, is summed straight from the samples and kept only at the
places they reach; on a card it runs through the same cuFFT callbacks, coil
kernels and coil slabs as the Cartesian normal.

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
