# Regularized least squares

This page supplements {doc}`../../explanations/solvers` and {doc}`../../explanations/regularizers` with regularization functionals and convergence conditions. Implementations are in `src/bartorch/optim/_linear.py`, `_blocks.py`, `src/bartorch/priors/` and `src/bartorch/apps/_pics.py`. See `tests/test_optim_iterators.py`, `tests/test_solve.py`, `tests/test_priors.py` and `tests/test_apps.py`.

## Regularization functionals

| Regularization | $R(x)$ | Effect |
| --- | --- | --- |
| Tikhonov | $\tfrac12 \lVert x \rVert_2^2$ | Solution $(A^HA + \lambda I)^{-1}A^Hy$: the component along $v_i$ is weighted by $\sigma_i^2/(\sigma_i^2+\lambda)$.  Not a spatial smoothness prior. |
| Generalized Tikhonov | $\tfrac12 \lVert Gx - b \rVert_2^2$ | Shrinkage toward a reference $b$, or, with $G$ a finite difference, a quadratic smoothness prior |
| Sparsity in a transform | $\lVert \Psi x \rVert_1$ | Few significant coefficients, for example of a wavelet transform[^lustig] |
| Total variation | $\sum_r \lVert (\nabla x)_r \rVert_2$ | Piecewise-constant images[^rof] |
| Locally low rank | $\sum_b \lVert B_b x \rVert_*$ | Image blocks, as matrices over a contrast or coefficient axis, of low rank |

Quadratic regularization preserves a linear least-squares objective. {func}`~bartorch.optim.cg` includes {class}`~bartorch.optim.Tikhonov` terms as additional linear residuals. The sparsity, TV and nuclear-norm penalties are nonsmooth.

## Proximal operators

The data term $f(x) = \tfrac12\lVert Ax-y\rVert_2^2$ has gradient $A^H(Ax-y)$,
Lipschitz continuous with $L = \lambda_{\max}(A^HA)$.  A nonsmooth $g$ enters
through

$$
\operatorname{prox}_{\tau g}(v) = \arg\min_u \; \tfrac12 \lVert u - v \rVert_2^2 + \tau g(u),
$$

defined for proper, closed, convex $g$ and $\tau > 0$.  For complex $\ell_1$ regularization, the proximal operator soft-thresholds the magnitude while preserving phase and maps zero to zero. Joint thresholding (e.g. isotropic TV or `joint_axes`) uses the group's $\ell_2$ norm in place of $\lvert v_i\rvert$.  For the indicator function of a convex set it is
the projection onto the set.

A term of {mod}`bartorch.priors` is $g(Gx)$.  For unitary $G$,
$\operatorname{prox}_{\tau g\circ G}(v) = G^H\operatorname{prox}_{\tau g}(Gv)$,
and BART's wavelet and locally low-rank terms apply their transform inside the
proximal operator and have $G = I$.  This is exact for the Haar wavelet on even
lengths, which is orthogonal, and for non-overlapping blocks.  BART's Daubechies
and CDF 4/4 transforms in symmetric extension produce more coefficients than
samples and are not orthogonal (`test_synthesis_is_not_the_adjoint_of_a_redundant_transform`
in `tests/test_wavelet_thresh.py`); with them, with overlapping blocks, and with
the random shifts both terms draw by default, the step approximates that
proximal operator.  A general nonunitary transform $G$ must be applied explicitly by the solver.

## Iterations

| Algorithm | Problem and splitting | Transform $G$ | Per iteration | Convergence conditions |
| --- | --- | --- | --- | --- |
| CG | $\min \tfrac12\lVert Ax-y\rVert^2 + \tfrac{\lambda}{2}\lVert x\rVert^2 + \sum_i \tfrac{w_i}{2}\lVert G_ix-b_i\rVert^2$ | Any, inside the quadratic terms | One normal operator | Positive definite normal operator for standard CG convergence; compatible positive semidefinite systems can be solved on the range |
| IST | $x \leftarrow \operatorname{prox}_{\tau g}(x - \tau\nabla f(x))$ | $I$ only | One normal operator, one proximal operator | Convex $f$, $g$; $0 < \tau \le 1/L$; objective error $O(1/k)$ |
| FISTA | IST with Nesterov momentum | $I$ only | As IST | As IST; objective error $O(1/k^2)$[^beck] |
| ADMM | $f(x) + \sum_j g_j(z_j)$ subject to $z_j = G_jx$ | Any | A CG solve with $A^HA + \rho\sum_j G_j^HG_j$, one proximal operator per term, a dual update | Proper closed convex terms, existence of a saddle point and adequately solved subproblems; $\rho>0$[^boyd] |
| Primal-dual (Chambolle–Pock) | Saddle-point form with a dual variable per $g_j(G_jx)$ | Any | $A$, $G_j$, their adjoints and proximal operators; no inner solve | Convex terms, $\sigma\tau\lVert K\rVert^2 < 1$ for the stacked operator $K$[^chambolle] |
| POCS | Repeated projection onto convex sets | Inside the projections | One projection per set | Closed convex sets with nonempty intersection |

### Iteration parameters and automatic selection

- **Step size:** IST, FISTA and primal-dual use the BART default of 0.95. Eigenvalue normalization requires `eigen=True` (or `eigen_step=True` in `apps.pics`).
- **ADMM iteration budget:** `maxiter` counts inner CG iterations across the complete solve. It is not the number of outer ADMM updates.
- **Automatic selection:** `apps.pics` follows BART's `italgo_choose`: CG without regularization or with only an $\ell_2$ penalty; ADMM for total-variation-type or imaginary-part terms; otherwise FISTA for a single term and ADMM for multiple terms.
- **Unsupported algorithms:** BART's NIHT performs an in-place normal application (`iter/niht.c`), whereas its `lsqr2` operator prohibits this (`iter/lsqr.c`). `apps.pics` therefore rejects `solver="niht"`; the CLI rejects `-R H` and `-R N`.

The primal-dual API defines `step_ratio` as $\sigma/\tau$. BART's `sigma_tau_ratio` instead denotes its square root: `grecon/italgo.c` multiplies $\sigma$ and divides $\tau$ by that value. Since `pics` uses the data scale $s$ for BART's parameter, the Python app passes `step_ratio` $=s^2$.

## References

[^lustig]: Lustig M, Donoho D, Pauly JM. Sparse MRI: the application of compressed sensing for rapid MR imaging. *Magn Reson Med* 58(6):1182–1195 (2007). [doi:10.1002/mrm.21391](https://doi.org/10.1002/mrm.21391)

[^rof]: Rudin LI, Osher S, Fatemi E. Nonlinear total variation based noise removal algorithms. *Physica D* 60(1–4):259–268 (1992). [doi:10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)

[^beck]: Beck A, Teboulle M. A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM J Imaging Sci* 2(1):183–202 (2009). [doi:10.1137/080716542](https://doi.org/10.1137/080716542)

[^boyd]: Boyd S, Parikh N, Chu E, Peleato B, Eckstein J. Distributed optimization and statistical learning via the alternating direction method of multipliers. *Found Trends Mach Learn* 3(1):1–122 (2011). [doi:10.1561/2200000016](https://doi.org/10.1561/2200000016)

[^chambolle]: Chambolle A, Pock T. A first-order primal-dual algorithm for convex problems with applications to imaging. *J Math Imaging Vis* 40(1):120–145 (2011). [doi:10.1007/s10851-010-0251-1](https://doi.org/10.1007/s10851-010-0251-1)

Further reading: Parikh N, Boyd S. Proximal algorithms. *Found Trends Optim* 1(3):127–239 (2014). [doi:10.1561/2400000003](https://doi.org/10.1561/2400000003)
