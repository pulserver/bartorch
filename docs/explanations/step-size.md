# Step size and regularization weight

```{admonition} TL;DR
:class: tldr

- The proximal-gradient step is scaled using the largest eigenvalue of $A^HA$.
- Data normalization with {func}`~bartorch.optim.data_scaling` makes the weight less sensitive to overall intensity scale.
```

Proximal-gradient methods converge only with a step below a bound set by the encoding, and the weight $\lambda$ of a penalty means something only relative to the scale of the data. Both are set before a solve.

## Step size

The gradient of $\tfrac12\lVert Ax-y\rVert^2$ is Lipschitz continuous with constant $L = \lambda_{\max}(A^HA)$. A conventional step-size choice for IST and FISTA is $0<\tau\leq 1/L$ for a convex objective with an exact proximal operator.
Their default step, BART's, is 0.95 and is not divided by $L$; it suits
Cartesian SENSE with a unitary FFT, a binary pattern and sensitivities of unit
root sum of squares, where $L$ is at most one (0.998 for the problem in the
figure, from {func}`~bartorch.optim.maxeigen`). For another encoding, a
non-Cartesian one in particular, use `eigen=True` in the solver (or `eigen_step=True` in `apps.pics`). BART estimates $L$ by 30 power iterations and divides the supplied step by that estimate. The power iteration
starts from a random vector, so two such runs agree to its convergence and not
to the bit. ADMM uses a penalty parameter $\rho$ rather than the proximal-gradient step size; its selection affects convergence.

## Data scaling

$\lambda$ is relative to the image and data scaling: multiplying both by a positive constant $c$ scales the squared data term by $c^2$, but the $\ell_1$ and TV penalties by $c$. The same numerical weight therefore changes the balance. BART's reconstructions therefore divide the data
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

:::{note}
- {doc}`../api/optim`: {func}`~bartorch.optim.maxeigen`, {func}`~bartorch.optim.data_scaling` and the step settings of each solver.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-regularized-reconstruction`: the weight of each term swept on one acquisition.
:::
