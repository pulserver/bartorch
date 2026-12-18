# Model-based reconstruction

```{admonition} TL;DR
:class: tldr

- A nonlinear model is linearized at each Gauss-Newton step, and each step is a regularized linear solve of the earlier pages.
- The regularization weight and stopping iteration affect stability and bias.
```

When the unknowns include both the image and coil sensitivities, their product makes MRI reconstruction nonlinear. Quantitative MRI adds a signal model relating the tissue parameters to the measured contrasts. Model-based reconstruction fits parameter maps directly to k-space through the forward model $y_{c,e}=P_eF(S_c M_e(\theta))$, where $c$ indexes receive coils and $e$ indexes contrasts, rather than reconstructing each contrast independently and fitting thereafter.

```{image} ../_static/figures/model-irgnm.svg
:class: plot
:alt: Left, the eight echoes of one voxel with the decay fitted after Gauss-Newton steps 2, 6 and 16; right, the median relative T2 error over sixteen steps beside the Tikhonov weight, which halves each step
```

A $T_2$ decay fitted voxel by voxel by {class}`~bartorch.nlop.IRGNMBlock`
initialized at 80 ms and regularized towards the midpoint of the $T_2$ bounds
(`scripts/figures/model.py`). Early iterations remain near the reference because of strong regularization; error decreases as the weight $\alpha_k$ decreases and data consistency becomes dominant.

## Signal models

Quantitative mapping estimates tissue parameters from images whose intensity
depends on them through the sequence: a multi-echo acquisition has the signal
$S(\mathrm{TE}) = M_0\, e^{-\mathrm{TE}/T_2}$, an inversion-recovery
acquisition a recovery curve in $T_1$. The conventional route reconstructs one
image per echo or inversion time and fits each voxel afterwards, so artefacts in individual images can bias that fit. Model-based reconstruction puts the signal model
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

- $x_k$ is the stacked estimate of the parameter maps and the coil maps at step $k$, and $x_{\mathrm{ref}}$ the regularization reference.
- $F$ is the forward model and $DF = DF_{x_k}$ its Jacobian at $x_k$; $DF^H$ is the adjoint of $DF$.
- $y$ is the measured data and $\alpha_k > 0$ the regularization weight at step $k$.

The weight decays geometrically,
$\alpha_{k+1} = (\alpha_k - \alpha_{\min})/q + \alpha_{\min}$, with $q = 2$ by
default.[^bakushinsky] Here $\alpha_{\min}$ is the smallest weight and $q$ the decay factor. The number of steps
is a regularization parameter: early stopping can suppress noise amplification but may retain bias from the initial estimate or reference.

## Sobolev weighting

The product $S_c \cdot x$ is invariant under reciprocal spatial scaling of the sensitivity maps and image by a nonzero function. `nlinv` solves for the coils as k-space
coefficients $\hat{s}$ with $S = \mathcal{F}^{-1}[(1 + a|k|^2)^{-b/2}\hat{s}]$,
so the penalty on $\hat{s}$ is a Sobolev norm of $S$ which promotes smooth sensitivities and assigns high spatial frequencies primarily to the image.[^nlinv] `moba` uses the same weighting for its coils,
and `apps.moba(smooth=...)` applies it to a parameter map such as B1 or B0.

## Bounded parameters

A bounded parameter is solved for through a transformed variable: a scaled
sigmoid for a two-sided bound, a softplus for a one-sided one. The transformed variables keep iterates inside the bounds; sensible scaling can also improve conditioning when parameters have different units. The data term remains
nonconvex in $\theta$, so the solution can depend on initialization.[^sumpf] Supported command-line options and conditions for direct BART execution are documented in
{doc}`../developer-guide/internals/model-based`.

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
