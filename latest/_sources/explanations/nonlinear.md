# Model-based reconstruction

```{admonition} TL;DR
:class: tldr

- A nonlinear model is linearized at each Gauss-Newton step, and each step is a regularized linear solve of the earlier pages.
- The iteration count and the decaying weight regularize the estimate.
```

The coil maps of the slice were estimated once from its calibration lines and then held fixed. Estimating them jointly with the image removes that step, but the product of two unknowns makes the model nonlinear. The same holds when the unknowns are relaxation times fitted to a series of images.

A forward model is nonlinear when the coil sensitivities are unknowns
alongside the image, or when the image is a function of tissue parameters such
as $T_1$ or $T_2$. Model-based reconstruction fits the parameter maps directly
to k-space, $y_{c,e} = P_e F (S_c \cdot M_e(\theta))$, so every contrast
constrains the same few maps.

```{image} ../_static/figures/model-irgnm.svg
:class: plot
:alt: Left, the eight echoes of one voxel with the decay fitted after Gauss-Newton steps 2, 6 and 16; right, the median relative T2 error over sixteen steps beside the Tikhonov weight, which halves each step
```

A $T_2$ decay fitted voxel by voxel by {class}`~bartorch.nlop.IRGNMBlock`
from a start of 80 ms, regularized towards the middle of the $T_2$ bound
(`scripts/figures/model.py`). The early, strongly weighted steps stay near
the centre; the error falls once $\alpha_k$ is small enough for the data to
dominate.

## Signal models

Quantitative mapping estimates tissue parameters from images whose intensity
depends on them through the sequence: a multi-echo acquisition has the signal
$S(\mathrm{TE}) = M_0\, e^{-\mathrm{TE}/T_2}$, an inversion-recovery
acquisition a recovery curve in $T_1$. The conventional route reconstructs one
image per echo or inversion time and fits each voxel afterwards, so every image
must be good on its own. Model-based reconstruction puts the signal model
$M_e(\theta)$ in the forward model and fits the parameter maps $\theta$ to the
k-space data of all contrasts at once, so the contrasts share the maps and may
be undersampled differently. The forward model is nonlinear because the signal
is nonlinear in $\theta$, and, when the coil sensitivities are estimated as well,
because they multiply the image. A nonlinear problem is solved by a sequence of
linear ones, which is the Gauss-Newton step below.

## Gauss-Newton step

Each step linearizes $F$ at the iterate $x_k$ and solves a Tikhonov-regularized
least-squares problem centred on $x_{\mathrm{ref}}$:

$$
x_{k+1} = x_k + (DF^H DF + \alpha_k I)^{-1}\left[DF^H (y - F(x_k)) - \alpha_k (x_k - x_{\mathrm{ref}})\right],
$$

Where:

- $x_k$ is the stacked estimate of the parameter maps and the coil maps at step $k$, and $x_{\mathrm{ref}}$ the reference it is pulled towards.
- $F$ is the forward model and $DF = DF_{x_k}$ its Jacobian at $x_k$; $DF^H$ is the adjoint of $DF$.
- $y$ is the measured data and $\alpha_k > 0$ the regularization weight at step $k$.

The weight decays geometrically,
$\alpha_{k+1} = (\alpha_k - \alpha_{\min})/q + \alpha_{\min}$, with $q = 2$ by
default.[^bakushinsky] Here $\alpha_{\min}$ is the smallest weight and $q$ the decay factor. The number of steps
is a regularization parameter: stopping early gives a smoother estimate.

## Sobolev weighting

In $S_c \cdot x$ any nonzero function can move from the coils to the image
without changing the data. `nlinv` solves for the coils as k-space
coefficients $\hat{s}$ with $S = \mathcal{F}^{-1}[(1 + a|k|^2)^{-b/2}\hat{s}]$,
so the penalty on $\hat{s}$ is a Sobolev norm of $S$ and the image receives the
high spatial frequencies.[^nlinv] `moba` uses the same weighting for its coils,
and `apps.moba(smooth=...)` applies it to a parameter map such as B1 or B0.

## Bounded parameters

A bounded parameter is solved for through a transformed variable: a scaled
sigmoid for a two-sided bound, a softplus for a one-sided one. Every iterate
then maps inside the bound, and a millisecond relaxation time and a
dimensionless fraction take steps of comparable size. The data term remains
nonconvex in $\theta$, so the result depends on the start.[^sumpf] Which
command lines the apps answer, and why the others go to BART, is listed in
{doc}`../developer-guide/internals/model-based`.

The penalties so far were formulas tuned by hand; the next page learns them.

:::{note}
- {doc}`../api/nlop` and {doc}`../api/apps`: the operators, the signal models, IRGNM and the apps.
:::

:::{tip}
- {doc}`../auto_examples/02-parallel-imaging/02-nonlinear-inversion`: image and coils by Gauss-Newton.
- {doc}`../auto_examples/05-model-based/01-quantitative-models`: a $T_2$ map by voxel-wise fit and by fit to k-space.
- {doc}`../auto_examples/08-workflows/02-subspace-t1-mapping`: the linear alternative, a subspace reconstruction followed by a fit.
:::

## References

[^bakushinsky]: Bakushinsky AB, Kokurin MY. *Iterative Methods for Approximate Solution of Inverse Problems.* Springer (2004). [doi:10.1007/978-1-4020-3122-9](https://doi.org/10.1007/978-1-4020-3122-9)

[^nlinv]: Uecker M, Hohage T, Block KT, Frahm J. Image reconstruction by regularized nonlinear inversion—joint estimation of coil sensitivities and image content. *Magn Reson Med* 60(3):674–682 (2008). [doi:10.1002/mrm.21691](https://doi.org/10.1002/mrm.21691)

[^sumpf]: Sumpf TJ, Uecker M, Boretius S, Frahm J. Model-based nonlinear inverse reconstruction for T2 mapping using highly undersampled spin-echo MRI. *J Magn Reson Imaging* 34(2):420–428 (2011). [doi:10.1002/jmri.22634](https://doi.org/10.1002/jmri.22634)
