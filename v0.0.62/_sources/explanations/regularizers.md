# Regularizers

```{admonition} TL;DR
:class: tldr

- A reconstruction minimizes $\tfrac12\lVert Ax-y\rVert_2^2 + \lambda g(Gx)$; the penalty $g$ and its transform $G$ specify the prior.
- Proximal algorithms use the penalty's proximal operator; for $\ell_1$ it is soft thresholding.
```

The data term alone may be poorly conditioned or underdetermined when k-space is undersampled. A regularizer constrains the reconstruction using prior information: sparsity in a transform domain, piecewise-smooth intensity, low rank across contrasts or non-negativity. Its weight determines the trade-off between data consistency and the assumed prior.

Compressed sensing relies on compressibility and incoherent undersampling. MR images often admit a sparse representation in wavelets or finite differences. Incoherent sampling distributes aliasing across many transform coefficients rather than producing a few strong coherent replicas. An appropriate sparsity penalty then promotes the significant image coefficients while suppressing undersampling artefacts.[^lustig] This is a property of the sampling scheme and image representation together, not a guarantee of artefact-free recovery.

The regularized estimate is

$$
\hat{x} = \arg\min_x \; \tfrac12 \lVert Ax - y \rVert_2^2 + \lambda\, g(Gx),
$$

Where:

- $A$ is the encoding operator, $y$ the measured samples and $x$ the image.
- $g$ is the penalty, $G$ the transform it acts on and $\lambda \ge 0$ its weight.

The proximal operator of $g$ with weight $\tau\lambda$ is

$$
\operatorname{prox}_{\tau\lambda g}(v) = \arg\min_u \; \tfrac12 \lVert u - v \rVert_2^2 + \tau\lambda\, g(u),
$$

It balances proximity to $v$ against the penalty $g$. Here $\tau > 0$ is the solver's step size; in proximal gradient, $v$ is the estimate after the data-gradient step. For $g = \lVert\cdot\rVert_1$
it is soft thresholding,
$\operatorname{prox}(v)_i = \frac{v_i}{\lvert v_i\rvert}\max(\lvert v_i\rvert - \tau\lambda, 0)$:
entries with modulus below $\tau\lambda$ are set to zero, the others are shrunk
by $\tau\lambda$, and the complex phase is preserved. With $\tau\lambda = 1$, the entries $(0.4,\,-2.5,\,3\mathrm{i})$ become $(0,\,-1.5,\,2\mathrm{i})$. Applied to wavelet coefficients, thresholding favours the dominant coefficients. Weak detail and noise can both be attenuated.

```{image} ../_static/figures/reg-proximal-operator.svg
:class: plot
:alt: Top left, soft thresholding as a function of its input for thresholds 0.5, 1 and 2, zero within the threshold and parallel to the identity outside it. Top right, the Haar coefficients of a noisy piecewise-constant signal, with the 33 that survive a threshold of 0.3 marked. Bottom, the noisy signal and the output of the wavelet term's proximal operator, which follows the noiseless steps.
:width: 100%
```

The figure is computed with {func}`~bartorch.soft_thresh`,
{func}`~bartorch.fwt` and a {class}`~bartorch.priors.Wavelet` term with the
Haar wavelet and no random shift. `term.prox(x, gamma)` thresholds at `gamma`
times the term's weight: the weight is part of the term, and `gamma` is the
solver's step.

## Proximal operators of the terms

For $\tfrac{\lambda}{2}\lVert x\rVert_2^2$ ({class}`~bartorch.priors.L2`) the
proximal operator is the scaling $v/(1+\tau\lambda)$. Total variation
thresholds the finite differences jointly, the components of each voxel's
gradient by their Euclidean norm (isotropic TV). The locally low-rank term
soft-thresholds the singular values of image blocks, and
{class}`~bartorch.priors.NonNegative` projects onto the nonnegative real and imaginary orthants.
`joint_axes` makes any thresholding term shrink a group of entries by its norm,
for example across coils or contrasts. The wavelet term transforms, thresholds
and transforms back.

## Terms on a transformed variable

When $G$ is unitary, $\operatorname{prox}_{g\circ G}(v) = G^H \operatorname{prox}_g(Gv)$.
The wavelet and locally low-rank terms use this form: they apply their
transform inside the proximal operator and report $G = I$. The step is exact
for the Haar wavelet on even lengths and non-overlapping blocks without random
shifts, and an approximation with the redundant Daubechies and CDF wavelets,
overlapping blocks or cycle spinning. For a general non-unitary $G$, such as finite differences for TV, the proximal operator of $g\circ G$ cannot in general be evaluated by transform, threshold and inverse transform. bartorch also represents {class}`~bartorch.priors.FourierL1` and {class}`~bartorch.priors.Laplace` using an explicit transform. Terms with an explicit $G$ require ADMM or the primal-dual method in this API, rather than IST or FISTA. Total generalized variation and the two
infimal convolutions introduce auxiliary variables and also require ADMM or a primal-dual solver. The tables in {doc}`../api/priors` document the transforms and compatible solvers; see {doc}`solvers` for algorithm selection.

## Implicit priors

Plug-and-play reconstruction replaces $\operatorname{prox}_{\tau\lambda g}$ with
a denoiser $D_\sigma$, called as `denoiser(x, sigma)` with no explicit $g$.
{class}`~bartorch.priors.ImplicitPrior` is accepted wherever a proximal term is; with
`spatial=` converts complex images to normalized real-valued network inputs and converts the network output back to complex images, and with `transform=` it is applied to $Gx$, for a network trained
on contrast-weighted images while the solver works on subspace coefficients.
When the denoiser and any transformations support differentiation, a solve containing this prior can be trained end to end ({doc}`learned-reconstruction`).

## Bayesian interpretation

With complex Gaussian noise, white after prewhitening, the data term is the
negative log-likelihood up to a constant, and $\lambda g(Gx)$ is the negative
logarithm of a prior density, so the minimizer is a maximum a posteriori
estimate.[^pyxu] A Gaussian prior on $x$ gives the $\ell_2$ term, a Laplace
prior on wavelet coefficients the wavelet $\ell_1$ term, and a Laplace prior on
the gradient magnitude total variation.

:::{note}
- {doc}`../api/priors`: every term, its functional, its transform and the solvers that take it.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-regularized-reconstruction`: Tikhonov, wavelet and total-variation terms on one acquisition, and their weights.
- {doc}`../auto_examples/06-learning/01-plug-and-play`: a pretrained denoiser in place of the term.
:::

## References

[^lustig]: Lustig M, Donoho D, Pauly JM. Sparse MRI: the application of compressed sensing for rapid MR imaging. *Magn Reson Med* 58(6):1182–1195 (2007). [doi:10.1002/mrm.21391](https://doi.org/10.1002/mrm.21391)

[^pyxu]: Pyxu developers. Pyxu documentation, <https://pyxu-org.github.io/>: the guides on functionals, optimization algorithms and their Bayesian reading.
