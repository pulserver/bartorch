# Step size and regularization weight

```{admonition} TL;DR
:class: tldr

- The step of FISTA and IST is bounded by the largest eigenvalue of $A^HA$, estimated by power iteration.
- Dividing the data by {func}`~bartorch.optim.data_scaling` makes a weight carry over between datasets.
```

Proximal-gradient methods converge only with a step below a bound set by the encoding, and the weight $\lambda$ of a penalty means something only relative to the scale of the data. Both are set before a solve.

## Step size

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

## Data scaling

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

The reconstruction of the slice is now fully specified. How each call runs follows.

:::{note}
- {doc}`../api/optim`: {func}`~bartorch.optim.maxeigen`, {func}`~bartorch.optim.data_scaling` and the step settings of each solver.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-regularized-reconstruction`: the weight of each term swept on one acquisition.
:::
