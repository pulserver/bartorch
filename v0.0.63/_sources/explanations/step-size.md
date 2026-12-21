# Step size and regularization weight

```{admonition} TL;DR
:class: tldr

- The proximal-gradient step is scaled using the largest eigenvalue of $A^HA$.
- Data normalization with {func}`~bartorch.optim.data_scaling` makes the weight less sensitive to overall intensity scale.
```

The encoding determines the admissible step size for proximal-gradient methods. The regularization weight $\lambda$ must be interpreted relative to the scale of the data-consistency term.

## Step size

The gradient of $\tfrac12\lVert Ax-y\rVert^2$ is Lipschitz continuous with constant $L = \lambda_{\max}(A^HA)$. A conventional step-size choice for IST and FISTA is $0<\tau\leq 1/L$ for a convex objective with an exact proximal operator.
The default step size follows BART (0.95 without division by $L$). This value is appropriate for
Cartesian SENSE with a unitary FFT, a binary pattern and sensitivities of unit
root sum of squares, where $L$ is at most one (0.998 for the problem in the
figure, from {func}`~bartorch.optim.maxeigen`). For another encoding, a
non-Cartesian one in particular, use `eigen=True` in the solver (or `eigen_step=True` in `apps.pics`). BART estimates $L$ by 30 power iterations and divides the supplied step by that estimate. Power iteration starts from a random vector; repeated estimates may differ within the convergence tolerance rather than agree bitwise. ADMM uses a penalty parameter $\rho$ rather than the proximal-gradient step size; its selection affects convergence.

## Data scaling

$\lambda$ is relative to the image and data scaling: multiplying both by a positive constant $c$ scales the squared data term by $c^2$, but the $\ell_1$ and TV penalties by $c$. The same numerical weight therefore changes the balance. BART normalizes the data before reconstruction. {func}`~bartorch.optim.data_scaling` computes the normalization factor using the following estimator:

- For Cartesian k-space without an encoding operator, compute the root-sum-of-squares image of the central k-space region (at most 32 samples along each axis).
- With an encoding `A`, use the magnitude of the adjoint image $\lvert A^Hy\rvert$.

Let $p_{90}$ and $p_{50}$ denote the 90th percentile and median of the image magnitudes. Use $p_{90}$ unless the maximum magnitude exceeds $p_{90} + 2(p_{90}-p_{50})$, in which case use the maximum. {func}`~bartorch.apps.pics` divides its input by the estimated factor unless `scaling` is supplied. By default, the reconstructed image is rescaled to the original data units, corresponding to BART `pics -S`; `rescale=False` returns the normalized image.

:::{note}
- {doc}`../api/optim`: {func}`~bartorch.optim.maxeigen`, {func}`~bartorch.optim.data_scaling` and the step settings of each solver.
:::

:::{tip}
- {doc}`../auto_examples/03-regularization/02-regularized-reconstruction`: the weight of each term swept on one acquisition.
:::
