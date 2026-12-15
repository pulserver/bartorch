# Solvers

```{admonition} TL;DR
:class: tldr

- The terms decide the solver: CG for quadratic terms only, FISTA for one term with a proximal operator on the image, ADMM or the primal-dual method for a term on $Gx$ or several terms, IRGNM for a nonlinear model.
- {func}`~bartorch.apps.pics` makes this choice when no solver is named, as BART's `pics` does.
- Divide the data by {func}`~bartorch.optim.data_scaling` so that a weight carries over between datasets.
```

A solver of {mod}`bartorch.optim` minimizes
$\tfrac12\lVert Ax-y\rVert_2^2 + \lambda\,g(Gx)$ for an encoding $A$ and the
terms of {doc}`regularizers`, and is called as `solver(y, A)`. It is chosen
from the terms, then its step size or penalty parameter and its iteration
count. Each solver also exists as a step block, for a hand-written loop or an
unrolled network. Lesson 6 of the {doc}`Course <../examples/course>` runs
FISTA by hand and reproduces `pics` with it.

## Capabilities

:::{container} capabilities

- **Runs BART's IST, FISTA, ADMM and primal-dual iterations, with BART's step sizes, penalty updates and stopping rules.**

  Code: {mod}`bartorch.optim`. Tests: *ist is barts ist*; *fista is barts fista*; *admm is barts admm*; *pridu is barts pridu* (`test_optim_iterators.py`).
- **Solves quadratic penalties, generalized Tikhonov included, by conjugate gradients, and refuses a proximal term there.**

  Code: {class}`~bartorch.optim.CG`, {class}`~bartorch.optim.Tikhonov`. Tests: *a quadratic penalty is the normal equations it claims*; *cg takes quadratic terms and not proximal ones* (`test_solve.py`).
- **Chooses the iteration from the terms in `apps.pics`, as BART's `pics` chooses it.**

  Code: `_chosen` in `apps/_pics.py`. Tests: *the iteration is the one the terms choose*; *the app is the tool to the last bit* (`test_apps.py`).
- **Refuses hard-thresholding terms in `apps.pics` with a message naming the cause: BART's NIHT iteration applies the normal operator in place, which the operator it is handed asserts against.**

  Code: `_NIHT` in `apps/_pics.py`. Tests: *niht cannot run because bart asserts against its own iteration* (`test_solve.py`); *the iteration is the one the terms choose* (`test_apps.py`).
- **Refuses a term on a transform in IST and FISTA, which BART would threshold on the image instead.**

  Code: `_refuse_transform` in `optim/_blocks.py`. Tests: *the thresholding iterations refuse a term over a transform*; *the proximal iterations take one term* (`test_optim_iterators.py`); *a first term over a transform is not thresholded on the image* (`test_apps.py`).
- **Estimates the largest eigenvalue of the normal operator by power iteration, and divides the step by it on request.**

  Code: {func}`~bartorch.optim.maxeigen`, `eigen=True`. Tests: *the largest eigenvalue is the operator the step divides by*; *the step is divided by the estimate* (`test_optim_iterators.py`).
- **Estimates the data scaling BART's reconstructions divide by, on a grid and along a trajectory.**

  Code: {func}`~bartorch.optim.data_scaling`. Tests: *the estimated scaling is the one the tool estimates*; *the scaling for a trajectory is the other branch* (`test_solve.py`).
- **Counts ADMM's `maxiter` in inner conjugate-gradient iterations, as BART does.**

  Code: {class}`~bartorch.optim.ADMM`. Tests: *barts budget is inner applications and not outer steps* (`test_optim_iterators.py`).
- **Exposes each iteration as a block with `start`, a step and `output`, whose loop is the solver.**

  Code: {class}`~bartorch.optim.FISTABlock` and the other blocks. Tests: *a stack with nothing learned is the solver to the bit* (`test_optim_blocks.py`).
- **Solves a nonlinear model by IRGNM, with any of these solvers inside each Gauss-Newton step.**

  Code: {class}`~bartorch.nlop.IRGNM`. Tests: *the python loop with conjugate gradients is the library to the last bit*; *a proximal inner solver reaches the same answer at no threshold* (`test_nlop_irgnm.py`).

:::

## Division of responsibility

- **BART**: the iterations, their step and penalty rules, the power iteration
  and the scaling estimate, configured through `italgo_config` and `lsqr2` as
  `pics` configures them.
- **bartorch**: the solver objects and step blocks, the choice in `apps.pics`,
  and the refusals of what BART would assert on or compute silently wrong.
- **BlochSim**: the signal models IRGNM fits ({doc}`nonlinear`).

## Method

### Measurement model

The data $y \in \mathbb{C}^M$ and the image $x \in \mathbb{C}^N$ are related by
$y = Ax + \varepsilon$, with $A$ the encoding operator and $\varepsilon$ noise
that is complex Gaussian with independent, identically distributed entries
after prewhitening.  $A$ is applied without being formed as a matrix.  The
adjoint $A^H$ is defined by $\langle Ax, y\rangle = \langle x, A^H y\rangle$,
and the normal operator $A^HA$ is self-adjoint and positive semidefinite.  Every
solver needs only applications of $A$ and $A^H$, or of $A^HA$.  $A^Hy$ is the
simplest estimate; for Cartesian SENSE it is the coil combination of the
zero-filled inverse FFTs and retains the aliasing.

### Least squares and conditioning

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
the problem is ill-conditioned rather than underdetermined; the spatially
resolved noise amplification is the g-factor of SENSE.[^pruessmann1999]  Beyond
the acceleration the coil geometry supports, and outside the region the coils
cover, $A$ is rank deficient.  The eigenvalues of $A^HA$ are the $\sigma_i^2$, so
$\kappa(A^HA) = \kappa(A)^2$.

### Conjugate gradients and early stopping

{class}`~bartorch.optim.CG` on the normal equations, started from $x_0 = 0$,
keeps its iterates in the range of $A^H$ and so converges to $x^\dagger$; a
nonzero $x_0$ keeps its null-space component.  On noisy data the iteration
shows semi-convergence: early iterates recover the components with large
$\sigma_i$, later ones fit the noise along those with small $\sigma_i$.  The
iteration count acts as a regularization parameter,[^hansen] as in iterative
SENSE,[^pruessmann2001] with a best value that depends on the data and the
noise level.

### Choice of solver

| Terms | Solver | Each iteration costs |
| --- | --- | --- |
| None, or quadratic only ({class}`~bartorch.optim.Tikhonov`, {class}`~bartorch.priors.L2`) | {class}`~bartorch.optim.CG` | one application of $A^HA$ |
| One term with $G = I$: {class}`~bartorch.priors.Wavelet`, {class}`~bartorch.priors.L1`, {class}`~bartorch.priors.LocallyLowRank` | {class}`~bartorch.optim.FISTA`[^beck] or {class}`~bartorch.optim.IST` | one $A^HA$ and one proximal operator |
| A term on $Gx$ (total variation, Fourier $\ell_1$, Laplace), several terms, or TGV | {class}`~bartorch.optim.ADMM`[^boyd] or {class}`~bartorch.optim.PRIDU`[^chambolle] | ADMM: a CG solve with $A^HA + \rho\sum_j G_j^HG_j$; PRIDU: $A$, $G_j$ and their adjoints, no inner solve |
| A forward model nonlinear in the unknowns | {class}`~bartorch.nlop.IRGNM` | a linear solve per Gauss-Newton step |

FISTA applies the proximal operator to the image after each gradient step on the
data term, so it cannot take a term $g(Gx)$ whose proximal operator is not one
of the image. BART's `pics` hands its IST and FISTA no transform and would
threshold the image itself; bartorch raises an error instead. ADMM introduces
$z_j = G_jx$ and alternates a least-squares update of $x$, a proximal step on
each $z_j$ and a dual update, which is what lets it take any $G_j$ and any number
of terms.

```{image} ../_static/figures/solvers-convergence.svg
:class: plot
:alt: Relative distance to the minimizer against applications of the normal operator, on a log scale, for IST, FISTA and ADMM at two penalty parameters. FISTA falls fastest and is below 1 per cent after about 60 applications; ADMM at rho 0.1 follows, ADMM at rho 0.5 is slower, and IST is slowest.
:width: 100%
```

The figure solves one problem, a $64^2$ phantom from four coils with about a
third of the phase encodes and a Haar wavelet term, with the step blocks of
{mod}`bartorch.optim`. On a term FISTA takes, FISTA reaches 1 % of the minimizer
after 62 applications of $A^HA$; after 120, ADMM is at 1.3 % with $\rho = 0.1$
and 3.7 % with $\rho = 0.5$, and IST at 7 %. ADMM is the solver for the terms
FISTA cannot take, not a faster alternative to it.

### Step size

The gradient of the data term is Lipschitz continuous with constant
$L = \lambda_{\max}(A^HA)$, and IST and FISTA converge for steps up to $1/L$.
Their default step, BART's, is 0.95 and is not divided by $L$; it suits
Cartesian SENSE with a unitary FFT, a binary pattern and sensitivities of unit
root sum of squares, where $L$ is at most one (0.998 for the problem in the
figure, from {func}`~bartorch.optim.maxeigen`). For another encoding, a
non-Cartesian one in particular, pass `eigen=True`, which divides the step by
a 30-iteration power estimate of $L$, as `pics -e` does. The power iteration
starts from a random vector, so two such runs agree to its convergence and not
to the bit. ADMM has no step; its penalty $\rho$ sets its speed, as the figure
shows.

### Data scaling

$\lambda$ has units: scaling the data and the image by $c$ scales the data
term by $c^2$ and an $\ell_1$ or TV term by $c$, so the same weight balances the
two differently. BART's reconstructions therefore divide the data
by an estimate of its scale before iterating, and a weight is chosen for the
divided data. {func}`~bartorch.optim.data_scaling` is that estimate: on a grid,
the 90th percentile of the magnitudes of the root-sum-of-squares image of the
fully sampled k-space centre (at most 32 samples per axis), or their maximum
when it exceeds that percentile by twice the percentile's distance from the
median; with an encoding `A`, the same rule on
$\lvert A^Hy\rvert$. {func}`~bartorch.apps.pics` divides by it unless
`scaling` is given, and multiplies the image back by it, as `pics -S` does, so that the
image is in the units of the data; `rescale=False` returns the image of the
divided data.

### Bayesian interpretation

With complex Gaussian noise, white after prewhitening, the data term is the
negative log-likelihood up to a constant, and $\lambda g(Gx)$ is the negative
logarithm of a prior density, so the minimizer is a maximum a posteriori
estimate.[^pyxu] A Gaussian prior on $x$ gives the $\ell_2$ term, a Laplace
prior on wavelet coefficients the wavelet $\ell_1$ term, and a Laplace prior on
the gradient magnitude total variation.

The proximal operators and the convergence conditions of each iteration are in
{doc}`../developer-guide/internals/solvers`.

## Examples

- {doc}`../auto_examples/03-regularization/02-operators-and-solvers`: `pics`
  assembled from an operator, a term and FISTA, and FISTA run block by block.
- {doc}`../auto_examples/03-regularization/01-regularized-reconstruction`:
  `apps.pics` with Tikhonov, wavelet and total-variation terms.
- {doc}`../api/optim`: every solver, step block and its settings.

## References

[^pruessmann1999]: Pruessmann KP, Weiger M, Scheidegger MB, Boesiger P. SENSE: sensitivity encoding for fast MRI. *Magn Reson Med* 42(5):952–962 (1999). [doi:10.1002/(SICI)1522-2594(199911)42:5\<952::AID-MRM16\>3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S)
[^pruessmann2001]: Pruessmann KP, Weiger M, Börnert P, Boesiger P. Advances in sensitivity encoding with arbitrary k-space trajectories. *Magn Reson Med* 46(4):638–651 (2001). [doi:10.1002/mrm.1241](https://doi.org/10.1002/mrm.1241)
[^hansen]: Hansen PC. *Rank-Deficient and Discrete Ill-Posed Problems: Numerical Aspects of Linear Inversion.* SIAM (1998). [doi:10.1137/1.9780898719697](https://doi.org/10.1137/1.9780898719697)

[^pyxu]: Pyxu developers. Pyxu documentation, <https://pyxu-org.github.io/>: the guides on functionals, optimization algorithms and their Bayesian reading.

[^beck]: Beck A, Teboulle M. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM J Imaging Sci* 2(1):183–202 (2009). [doi:10.1137/080716542](https://doi.org/10.1137/080716542)

[^boyd]: Boyd S, Parikh N, Chu E, Peleato B, Eckstein J. Distributed optimization and statistical learning via the alternating direction method of multipliers. *Found Trends Mach Learn* 3(1):1–122 (2011). [doi:10.1561/2200000016](https://doi.org/10.1561/2200000016)

[^chambolle]: Chambolle A, Pock T. A first-order primal-dual algorithm for convex problems with applications to imaging. *J Math Imaging Vis* 40(1):120–145 (2011). [doi:10.1007/s10851-010-0251-1](https://doi.org/10.1007/s10851-010-0251-1)
