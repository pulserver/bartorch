# Optimization

`bartorch.optim` provides BART's iterative algorithms for linear inverse problems.
Each algorithm is a function, `optim.fista(y, A, term, maxiter=30)`, with `y` the data and
`A` a {obj}`~bartorch.linop.LinearOperator`.  The iteration, step sizes, penalty updates and
stopping rules are BART's.  A leading axis of `y` beyond the codomain of `A` is a batch of
independent problems.

```{eval-rst}
.. py:module:: bartorch.optim
.. currentmodule:: bartorch.optim
```

## Solving

| Object | Problem | Regularization | Backward pass |
| --- | --- | --- | --- |
| {obj}`~bartorch.optim.cg` | $\min_x \lVert Ax-y\rVert^2 + \lambda\lVert x\rVert^2 + \sum_i w_i \lVert G_i x - b_i\rVert^2$ | {obj}`~bartorch.optim.Tikhonov` terms | Implicit: one further conjugate-gradient solve |
| {obj}`~bartorch.optim.ist` | $\min_x \tfrac12\lVert Ax-y\rVert^2 + g(x)$ | One term with $G = I$ | Unrolled |
| {obj}`~bartorch.optim.fista` | As `ist`, with momentum | One term with $G = I$ | Unrolled |
| {obj}`~bartorch.optim.admm` | $\min_x \tfrac12\lVert Ax-y\rVert^2 + \sum_j g_j(G_j x)$ | Any number of terms, any $G_j$ | Unrolled; each x-update implicit |
| {obj}`~bartorch.optim.pridu` | As `admm` | Any number of terms, any $G_j$ | Unrolled |
| {obj}`~bartorch.optim.pocs` | Feasibility: repeated projections, with no encoding | Projections and terms at unit weight | Unrolled |

Terms are the objects of {mod}`bartorch.priors`; an {obj}`~bartorch.priors.ImplicitPrior` is
accepted wherever a regularization term is.

## Configured solvers

A configured solver holds its settings and is applied to any data, `solver(y, A, x0=None)`.
`optim.fista(y, A, term, maxiter=30)` is `optim.FISTA(term, maxiter=30)(y, A)`.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.optim.CG` | Conjugate gradients on the normal equations, with Tikhonov terms |
| {obj}`~bartorch.optim.Tikhonov` | Quadratic penalty $w \lVert G x - b\rVert^2$ for {obj}`~bartorch.optim.CG` |
| {obj}`~bartorch.optim.IST` | Iterative soft thresholding (proximal gradient) |
| {obj}`~bartorch.optim.FISTA` | Fast iterative soft thresholding (accelerated proximal gradient) |
| {obj}`~bartorch.optim.ADMM` | Alternating direction method of multipliers |
| {obj}`~bartorch.optim.PRIDU` | Chambolle-Pock primal-dual iteration |
| {obj}`~bartorch.optim.POCS` | Projection onto convex sets, repeated sweeps |

## Unrolled iterations

`state = block.start(y, A, x0)` initializes a run, `state = block(state, A)` takes one step and
`block.output(state, A)` returns the image.  Step sizes and penalty weights are
`torch.nn.Parameter` objects, frozen until `requires_grad_()` is called on them.

| Object | Description |
| --- | --- |
| {obj}`~bartorch.optim.ISTBlock` | One iterative soft-thresholding step |
| {obj}`~bartorch.optim.FISTABlock` | One fast iterative soft-thresholding step |
| {obj}`~bartorch.optim.ADMMBlock` | One ADMM step |
| {obj}`~bartorch.optim.PRIDUBlock` | One primal-dual step |
| {obj}`~bartorch.optim.POCSBlock` | One sweep of the projections |
| {obj}`~bartorch.optim.FixedPoint` | A block iterated to its fixed point and differentiated implicitly there (deep equilibrium) |

## Scale and step size

| Object | Description |
| --- | --- |
| {obj}`~bartorch.optim.maxeigen` | Power-iteration estimate of the largest eigenvalue of $A^H A$ |
| {obj}`~bartorch.optim.mean_diagonal` | Hutchinson estimate of the mean diagonal of $A^H A$, the scale of a penalty |
| {obj}`~bartorch.optim.data_scaling` | BART's estimate of the data scale by which `pics` divides the data before it iterates |
