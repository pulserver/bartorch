# Regularization and denoising

`bartorch.priors` provides BART regularization functionals $g(Gx)$ as a proximal operator for $g$ and an optional linear transform $G$, for use by solvers in {mod}`bartorch.optim`. {obj}`~bartorch.priors.ImplicitPrior` substitutes an image denoiser for the proximal operator, including the conversion of complex data to real network inputs via `spatial=`. Standalone denoisers are also available. See {doc}`../explanations/regularizers`.

```{eval-rst}
.. py:module:: bartorch.priors
.. currentmodule:: bartorch.priors
```

$\lambda$ is the term's `weight`, relative to data divided by
{func}`~bartorch.optim.data_scaling`; $\lVert\cdot\rVert_1$ of a complex array is the sum of magnitudes. `joint_axes` defines groups on which the $\ell_2$ norm is evaluated before summation.  Every term is also accepted by
{func}`bartorch.apps.pics`.  {meth}`Regularizer.detach` detaches the term in a differentiable solve.

## Term classes

| Object | Description |
| --- | --- |
| {obj}`~bartorch.priors.Regularizer` | Base class: the proximal operator and the transform of a BART term |
| {obj}`~bartorch.priors.ImplicitPrior` | A denoiser or a real-valued image network in place of a proximal operator (plug-and-play), optionally through a transform |

## Sparsity-promoting terms

| Term | Functional $g(Gx)$ | Transform $G$ | Solvers |
| --- | --- | --- | --- |
| {obj}`~bartorch.priors.L1` | $\lambda\lVert x\rVert_1$ | $I$ | IST, FISTA, ADMM, PRIDU |
| {obj}`~bartorch.priors.Wavelet` | $\lambda\lVert \Psi x\rVert_1$ | $I$; $\Psi$ is inside the proximal operator | IST, FISTA, ADMM, PRIDU |
| {obj}`~bartorch.priors.FourierL1` | $\lambda\lVert F x\rVert_1$ | Fourier transform $F$ | ADMM, PRIDU |
| {obj}`~bartorch.priors.TotalVariation` | $\lambda\sum_r \lVert (\nabla x)_r\rVert_2$ (isotropic) | Finite differences $\nabla$ | ADMM, PRIDU |
| {obj}`~bartorch.priors.Laplace` | $\lambda\lVert L x\rVert_1$ | Laplacian $L$ | ADMM, PRIDU |
| {obj}`~bartorch.priors.ImaginaryL1` | $\lambda\lVert \operatorname{Im} x\rVert_1$ | Imaginary part | ADMM, PRIDU |

## Quadratic terms

| Term | Functional $g(Gx)$ | Transform $G$ | Solvers |
| --- | --- | --- | --- |
| {obj}`~bartorch.priors.L2` | $\tfrac{\lambda}{2}\lVert x\rVert_2^2$ | $I$ | IST, FISTA, ADMM, PRIDU |
| {obj}`~bartorch.priors.ImaginaryL2` | $\tfrac{\lambda}{2}\lVert \operatorname{Im} x\rVert_2^2$ | Imaginary part | ADMM, PRIDU |

## Low-rank terms

| Term | Functional $g(Gx)$ | Transform $G$ | Solvers |
| --- | --- | --- | --- |
| {obj}`~bartorch.priors.LocallyLowRank` | $\lambda\sum_b \lVert B_b x\rVert_*$ | $I$; the blocks are inside the proximal operator | IST, FISTA, ADMM, PRIDU |

## Constraints

| Term | Functional $g(Gx)$ | Transform $G$ | Solvers |
| --- | --- | --- | --- |
| {obj}`~bartorch.priors.NonNegative` | Indicator of $\operatorname{Re} x \ge 0$ and $\operatorname{Im} x \ge 0$ | $I$ | IST, FISTA, ADMM, PRIDU |

## Terms with auxiliary variables

The optimization variable is the image followed by auxiliary fields, whose dimensions depend on the complete set of regularizers. These terms require joint construction; solvers return only the image.

| Term | Functional $g(Gx)$ | Transform $G$ | Solvers |
| --- | --- | --- | --- |
| {obj}`~bartorch.priors.TotalGeneralizedVariation` | Second-order TGV | Extends the variable | ADMM, PRIDU |
| {obj}`~bartorch.priors.InfimalConvolutionTV` | Infimal convolution of two TV terms | Extends the variable | ADMM, PRIDU |
| {obj}`~bartorch.priors.InfimalConvolutionTGV` | Infimal convolution of two TGV terms | Extends the variable | ADMM, PRIDU |

## Denoisers

| Object | Description |
| --- | --- |
| {obj}`~bartorch.priors.rof` | Total-variation (Rudin-Osher-Fatemi) denoising |
| {obj}`~bartorch.priors.tgv` | Second-order total generalized variation denoising |
| {obj}`~bartorch.priors.nlmeans` | Non-local means filtering |
