# Encoding operators

An MR scanner does not record an image. Each receive coil records samples of
the Fourier transform of the transverse magnetization, weighted by that coil's
sensitivity, at the k-space positions the gradients select. Reconstruction
turns these samples back into an image. When every k-space line up to the
Nyquist limit is acquired, an inverse FFT per coil and a root-sum-of-squares
combination do this. Faster scans acquire fewer samples, and the image then has
to be estimated from incomplete, noisy data: an inverse problem.

The encoding operator $A$ is the linear map from the image to the acquired samples. It is the first object of every reconstruction in bartorch: the other pieces, penalties, solvers and networks, act on it or on its output. The running example of these pages is one slice of the numerical phantom, from 8 coils on a $256\times 256$ matrix, sampled at every fourth phase-encoding line plus 24 calibration lines, with noise.

## A non-ideal acquisition

The running example is one axial slice of the numerical phantom, received by 8
coils on a $256\times 256$ matrix. Every fourth phase-encoding line is acquired,
plus the 24 central lines for calibration, and each coil adds complex Gaussian
noise.

```python
import torch
import bartorch as bt

full = bt.tools.phantom(256, kspace=True, coils=8)          # (8, 1, 256, 256)
pattern = torch.zeros(256, 256)
pattern[::4, :] = 1
pattern[116:140, :] = 1                                      # calibration lines
noise = 0.01 * full.abs().max() * torch.randn_like(full)
kspace = pattern * (full + noise)
```

- `full` is the fully sampled multi-coil k-space of the phantom: coils, a single-slice $z$ axis, then $y$ and $x$.
- `pattern` keeps one phase-encoding line in four and the central block;
  rows are phase encodes, columns readout samples.
- `kspace` holds zeros where no line was acquired, as a scanner's raw data
  sorted onto the grid does.

## Zero-filled reconstruction

The simplest estimate treats the missing lines as zeros:

```python
coil_images = bt.ifft(kspace, axes=(-2, -1))
image = bt.rss(coil_images, axes=0)                          # (1, 256, 256)
```

- {func}`bartorch.ifft` is the centred inverse FFT over the two spatial axes.
- {func}`bartorch.rss` combines the coils as the root sum of squares.

Omitting three lines in four divides the field of view along the
phase-encoding direction by four. The phantom folds onto itself four times,
and the calibration block adds a blurred, unaliased copy on top. No filtering
of this image removes the folds, because each pixel now holds the sum of four
voxels a quarter of the field of view apart. Separating them needs a model of
how the coils saw each of the four.

## Signal equation

The scanner measures samples of the Fourier transform of the transverse magnetization $x(r)$, the image, at the k-space positions $k$ that the gradients select. A receive array of $C$ coils weights the image by the complex sensitivity $S_c(r)$ of each coil before the transform, and each coil adds noise:

$$
y_c(k) = \int S_c(r)\, x(r)\, e^{-2\pi i\, k\cdot r}\,\mathrm{d}r + \varepsilon_c(k).
$$

Where:

- $y_c(k)$ is the sample of coil $c$ at k-space position $k$ ($k$ in cycles per metre).
- $x(r)$ is the complex image at position $r$.
- $S_c(r)$ is the dimensionless complex sensitivity of coil $c$.
- $\varepsilon_c(k)$ is complex Gaussian noise.

On a Cartesian grid the integral becomes an FFT $F$, and an acquisition that omits phase-encoding lines applies a sampling pattern $P$ that keeps the acquired samples:

$$
y = P F S x + \varepsilon .
$$

Here $S$ multiplies the image by each coil's map, $F$ transforms every coil image and $P$ selects samples. Omitting lines shortens the scan by roughly the acceleration factor $R$ and aliases the image: voxels a distance $\mathrm{FOV}/R$ apart fold onto one another, and the coil sensitivities differ between them, which is what allows the inversion. The operator is never stored as a matrix; a solver applies it and its adjoint.

### Worked example

Two coils and $R=2$ in one dimension, with four voxels $x = (x_1,x_2,x_3,x_4)$. Keeping every second line folds $x_1$ onto $x_3$ and $x_2$ onto $x_4$. For the aliased pair $(x_1, x_3)$ the two coils record

$$
\begin{pmatrix} y_1 \\ y_2 \end{pmatrix} =
\begin{pmatrix} S_1(r_1) & S_1(r_3) \\ S_2(r_1) & S_2(r_3) \end{pmatrix}
\begin{pmatrix} x_1 \\ x_3 \end{pmatrix}.
$$

The $2\times 2$ matrix is invertible when the two coils see the two voxels differently, and the noise amplification of its inverse is the g-factor.

```{image} ../_static/encoding.svg
:class: only-light
:alt: The image or its coefficients x[a] is multiplied by the image-side factor I, transformed by T, multiplied by the k-space-side factor O, and summed over a to give the samples y
:width: 100%
```

```{image} ../_static/encoding-dark.svg
:class: only-dark
:alt: The image or its coefficients x[a] is multiplied by the image-side factor I, transformed by T, multiplied by the k-space-side factor O, and summed over a to give the samples y
:width: 100%
```

## Encoding form

For coil $c$, frame $t$ and sample $k$,

$$
y[c, t, k] = \sum_a O[a, t](k)\; T_t\!\left( I[c, a, t](r)\, x[a](r) \right)\!(k).
$$

Where:

- $y[c,t,k]$ is the sample of coil $c$, frame $t$ and k-space index $k$.
- $x[a](r)$ is the image, or coefficient image $a$ of a subspace, time segmentation[^sutton] or slice group.
- $I[c,a,t](r)$ is the image-side factor: the coil sensitivities and any spatial weight.
- $T_t$ is the transform: the FFT, the NUFFT or the wave transform.[^wave]
- $O[a,t](k)$ is the k-space-side factor: the sampling pattern, density weights, a subspace basis[^tamir] or a sample weight.

With $I = S$, $T = F$,
$O = P$ and one term this is SENSE, $A = PFS$.[^pruessmann] Each application
is one call into the library, and the coil images are never held for all coils
at once.

## The encoding of the slice

The coil maps of the slice come from its 24 calibration lines:

```python
maps = bt.tools.ecalib(kspace, maps=1)                       # (8, 1, 256, 256)
A = bt.linop.CartesianSense(maps, (1, 256, 256), pattern)
y = A(image)                                                   # predicted k-space
```

- {func}`~bartorch.tools.ecalib` estimates one set of sensitivities by ESPIRiT from the fully sampled centre.
- `A` is $PFS$ for the slice, with $F$ the centred unitary FFT; applying it to an image predicts the acquired samples, zero elsewhere.

## Normal operator

A solver applies $A^H A$ once per iteration. On a grid with a pattern it is
$\sum_c \overline{S_c} F^H P F S_c$, with a subspace kernel
$K_{aa'} = \sum_t \overline{\Phi_{at}} \Phi_{a't} P_t$ computed once. Along a
trajectory the transform's own normal is a convolution with a point spread
function ({doc}`non-cartesian`). `plan.normal` names which applies:
`"kernel"`, `"transform"`, or `"applications"`, the forward followed by the
adjoint.

## Summary

- The encoding $A = PFS$ predicts the acquired samples of the slice from an image; the coil sensitivities $S$ are what separates the folds.
- One form, $y = \sum_a O\,T(I\,x)$, covers SENSE, subspace, time-segmented and wave encodings.
- The FFT in $A$ assumes samples on the grid. A radial or spiral readout needs another transform.

:::{note}
- {doc}`../api/linop`: every operator and combinator.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-operators-and-solvers`: the SENSE operator built by hand, its adjoint checked, and an operator written in Python.
- {doc}`../auto_examples/07-tours/05-spiral-deblurring`: off-resonance correction of a spiral scan with {func}`~bartorch.linop.FieldCorrected`.
- {doc}`../auto_examples/08-workflows/02-subspace-t1-mapping`: a subspace encoding along a radial trajectory, and its plan.
:::

## References

[^sutton]: Sutton BP, Noll DC, Fessler JA. Fast, iterative image reconstruction for MRI in the presence of field inhomogeneities. *IEEE Trans Med Imaging* 22(2):178–188 (2003). [doi:10.1109/TMI.2002.808360](https://doi.org/10.1109/TMI.2002.808360)

[^wave]: Bilgic B, Gagoski BA, Cauley SF, Fan AP, Polimeni JR, Grant PE, Wald LL, Setsompop K. Wave-CAIPI for highly accelerated 3D imaging. *Magn Reson Med* 73(6):2152–2162 (2015). [doi:10.1002/mrm.25347](https://doi.org/10.1002/mrm.25347)

[^tamir]: Tamir JI, Uecker M, Chen W, Lai P, Alley MT, Vasanawala SS, Lustig M. T2 shuffling: sharp, multicontrast, volumetric fast spin-echo imaging. *Magn Reson Med* 77(1):180–195 (2017). [doi:10.1002/mrm.26102](https://doi.org/10.1002/mrm.26102)

[^pruessmann]: Pruessmann KP, Weiger M, Scheidegger MB, Boesiger P. SENSE: sensitivity encoding for fast MRI. *Magn Reson Med* 42(5):952–962 (1999). [doi:10.1002/(SICI)1522-2594(199911)42:5\<952::AID-MRM16\>3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S)
