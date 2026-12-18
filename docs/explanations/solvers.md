# Solvers

```{admonition} TL;DR
:class: tldr

- CG solves quadratic problems; FISTA supports a single image-domain proximal term; ADMM and primal-dual methods support transformed or multiple regularizers.
- {func}`~bartorch.apps.pics` makes this choice from the terms.
```

Iterative reconstruction minimizes an objective comprising data consistency and optional regularization. The solver is determined by the mathematical form of that objective: quadratic least squares, a penalty with an image-domain proximal operator, or multiple terms on transformed variables. Matrix-free algorithms operate directly on the encoding, its adjoint and the regularizers.

Reconstruction from undersampled data is the minimization

$$
\hat{x} = \arg\min_x\; \tfrac12\lVert Ax-y\rVert_2^2 + \lambda\, g(Gx).
$$

Where:

- $A$ is the encoding operator ({doc}`encoding`) and $y$ the measured samples.
- $g$ is a penalty and $G$ the transform it acts on ({doc}`regularizers`); $\lambda \ge 0$ is its weight.

## Measurement model

The data $y \in \mathbb{C}^M$ and the image $x \in \mathbb{C}^N$ are related by
$y = Ax + \varepsilon$, with $A$ the encoding operator and $\varepsilon$ noise
that is complex Gaussian with independent, identically distributed entries
after prewhitening.  $A$ is applied without being formed as a matrix.  The
adjoint $A^H$ is defined by $\langle Ax, y\rangle = \langle x, A^H y\rangle$,
and the normal operator $A^HA$ is self-adjoint and positive semidefinite.  The linear data term can be evaluated through applications of $A$ and $A^H$ or their normal operator $A^HA$; regularized solvers additionally apply the penalty transforms and proximal operators.  $A^Hy$ is the
simplest estimate; for Cartesian SENSE it is the coil combination of the
zero-filled inverse FFTs and retains the aliasing.

## Least squares and conditioning

The least-squares estimate solves the normal equations $A^HA\hat{x} = A^Hy$.
With the singular value decomposition $A = \sum_i \sigma_i u_i v_i^H$, the
minimizer of least norm is

$$
x^\dagger = \sum_{\sigma_i > 0} \frac{u_i^H y}{\sigma_i} \, v_i .
$$

| Property | Condition | Consequence |
| --- | --- | --- |
| Rank deficiency | some $x_0 \ne 0$ satisfy $Ax_0 = 0$ | $x^\dagger + x_0$ fits the data equally well; the data carry no information about $x_0$ |
| Ill-conditioning | full column rank, small $\sigma_{\min}$ | unique minimizer, with the noise along $v_i$ amplified by $1/\sigma_i$ |

An undersampled parallel-imaging acquisition measures fewer k-space positions
than the image has voxels, but each with several coils.  Where the coils
separate the voxels that alias onto one another, $A$ has full column rank and
the problem is ill-conditioned rather than underdetermined; the g-factor of SENSE specifies spatially varying noise amplification in excess of the intrinsic $\sqrt{R}$ undersampling penalty.[^pruessmann1999]  Beyond
the acceleration the coil geometry supports, and outside the region the coils
cover, $A$ is rank deficient.  The eigenvalues of $A^HA$ are the $\sigma_i^2$, so
$\kappa(A^HA) = \kappa(A)^2$.

## Conjugate gradients and early stopping

{func}`~bartorch.optim.cg` on the normal equations, started from $x_0 = 0$,
keeps its iterates in the range of $A^H$ and so converges to $x^\dagger$; a
nonzero $x_0$ keeps its null-space component.  On noisy data the iteration
shows semi-convergence: early iterates recover the components with large
$\sigma_i$, later ones fit the noise along those with small $\sigma_i$.  The
iteration count acts as a regularization parameter,[^hansen] as in iterative
SENSE,[^pruessmann2001] with a best value that depends on the data and the
noise level.

## Least squares on the slice

```python
import bartorch as bt

A = bt.linop.CartesianSense(maps, (1, 256, 256), pattern)
x = bt.optim.cg(kspace, A, maxiter=20)
```

- `A` is the encoding of the slice ({doc}`encoding`); `kspace` is `(8, 1, 256, 256)`, coils then a single-slice z axis, zero where `pattern` is zero.
- {func}`~bartorch.optim.cg` minimizes $\lVert Ax-y\rVert_2^2$ from a zero initialization. Early stopping via `maxiter` provides an implicit regularization.
- The result has the shape specified for the encoding, `(1, 256, 256)`. The spatially varying sensitivities help resolve the coherent aliasing of the zero-filled estimate.

## Choice of solver

| Terms | Solver | Each iteration costs |
| --- | --- | --- |
| None, or quadratic only ({class}`~bartorch.optim.Tikhonov`, {class}`~bartorch.priors.L2`) | {func}`~bartorch.optim.cg` | one application of $A^HA$ |
| One term with $G = I$: {class}`~bartorch.priors.Wavelet`, {class}`~bartorch.priors.L1`, {class}`~bartorch.priors.LocallyLowRank` | {func}`~bartorch.optim.fista`[^beck] or {func}`~bartorch.optim.ist` | one $A^HA$ and one proximal operator |
| A term on $Gx$ (total variation, Fourier $\ell_1$, Laplace), several terms, or TGV | {func}`~bartorch.optim.admm`[^boyd] or {func}`~bartorch.optim.pridu`[^chambolle] | ADMM: a CG solve with $A^HA + \rho\sum_j G_j^HG_j$; PRIDU: $A$, $G_j$ and their adjoints, no inner solve |
| A forward model nonlinear in the unknowns | {func}`~bartorch.nlop.irgnm` | a linear solve per Gauss-Newton step |

FISTA applies an image-domain proximal operator after each data-gradient step. Terms $g(Gx)$ without an image-domain proximal implementation are therefore unsupported by IST and FISTA. BART `pics` can omit the transform in these configurations; bartorch rejects them explicitly. ADMM introduces a splitting variable $z_j = G_j x$ for each regularizer and alternates a least-squares image update, a proximal update and a dual update. This accommodates multiple regularizers and general transforms $G_j$.

```{image} ../_static/figures/solvers-convergence.svg
:class: plot
:alt: Relative distance to the minimizer against applications of the normal operator, on a log scale, for IST, FISTA and ADMM at two penalty parameters. FISTA falls fastest and is below 1 per cent after about 60 applications; ADMM at rho 0.1 follows, ADMM at rho 0.5 is slower, and IST is slowest.
:width: 100%
```

The figure compares the iteration blocks in {mod}`bartorch.optim` on a $64^2$ phantom with four coils, approximately one third of the phase-encoding lines and Haar wavelet regularization. FISTA reaches 1% relative error with respect to the minimizer
after 62 applications of $A^HA$; after 120, ADMM is at 1.3 % with $\rho = 0.1$
and 3.7 % with $\rho = 0.5$, and IST at 7 %. This comparison illustrates a trade-off on this particular problem, not a general speed ranking. ADMM also supports transforms and multiple terms unavailable to FISTA.

## Penalized reconstruction of the slice

```python
import bartorch as bt

x = bt.apps.pics(kspace, maps, regularizers=bt.priors.Wavelet((-1, -2), 0.005))
```

- {func}`~bartorch.apps.pics` builds the encoding of the slice and selects FISTA for one wavelet term over the two in-plane axes; it returns the `(256, 256)` image.
- The weight $\lambda = 0.005$ applies to data scaled by {func}`~bartorch.optim.data_scaling`, which `pics` does by default.
- Against the least-squares image, the noise in the centre of the slice is suppressed; too large a weight blurs fine edges.

:::{note}
- {doc}`../api/optim`: every solver, step block and its settings.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/01-operators-and-solvers`: `pics` assembled from an operator, a term and FISTA, and FISTA run block by block.
- {doc}`../auto_examples/03-regularization/02-regularized-reconstruction`: `apps.pics` with Tikhonov, wavelet and total-variation terms.
:::

## References

[^pruessmann1999]: Pruessmann KP, Weiger M, Scheidegger MB, Boesiger P. SENSE: sensitivity encoding for fast MRI. *Magn Reson Med* 42(5):952–962 (1999). [doi:10.1002/(SICI)1522-2594(199911)42:5\<952::AID-MRM16\>3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S)

[^hansen]: Hansen PC. *Rank-Deficient and Discrete Ill-Posed Problems: Numerical Aspects of Linear Inversion.* SIAM (1998). [doi:10.1137/1.9780898719697](https://doi.org/10.1137/1.9780898719697)

[^pruessmann2001]: Pruessmann KP, Weiger M, Börnert P, Boesiger P. Advances in sensitivity encoding with arbitrary k-space trajectories. *Magn Reson Med* 46(4):638–651 (2001). [doi:10.1002/mrm.1241](https://doi.org/10.1002/mrm.1241)

[^beck]: Beck A, Teboulle M. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM J Imaging Sci* 2(1):183–202 (2009). [doi:10.1137/080716542](https://doi.org/10.1137/080716542)

[^boyd]: Boyd S, Parikh N, Chu E, Peleato B, Eckstein J. Distributed optimization and statistical learning via the alternating direction method of multipliers. *Found Trends Mach Learn* 3(1):1–122 (2011). [doi:10.1561/2200000016](https://doi.org/10.1561/2200000016)

[^chambolle]: Chambolle A, Pock T. A first-order primal-dual algorithm for convex problems with applications to imaging. *J Math Imaging Vis* 40(1):120–145 (2011). [doi:10.1007/s10851-010-0251-1](https://doi.org/10.1007/s10851-010-0251-1)
