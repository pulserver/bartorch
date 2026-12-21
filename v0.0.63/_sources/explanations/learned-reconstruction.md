# Learned reconstruction

```{admonition} TL;DR
:class: tldr

- A denoiser replaces the proximal operator, in a plug-and-play solve or an unrolled network.
- Linear operators use their adjoints for the backward pass; implicit differentiation of a regularized least-squares solve requires a second solve.
```

Learned reconstruction integrates a trained prior with the MRI forward model. A denoiser can replace a conventional regularizer during iterative reconstruction; alternatively, the iterations themselves can be included in a trainable network. bartorch also exposes differentiable operators and solvers for custom PyTorch training objectives.

```{image} ../_static/figures/learned-memory.svg
:class: plot
:alt: Memory held for the backward pass against the number of iterations of a proximal-gradient iteration with a U-Net prior: linear end to end, constant with detach, with checkpointing and for the fixed point
```

Memory retained by autograd after the forward pass of
{class}`~bartorch.optim.ISTBlock` with a U-Net in its proximal step
(`scripts/figures/learned.py`). End-to-end differentiation requires memory proportional to the iteration count. `detach=True` truncates gradients between iterations and retains a single iteration graph; `checkpoint=True` stores intermediate states and recomputes iterations during backpropagation, while
{class}`~bartorch.optim.FixedPoint` retains a single iteration graph at the fixed point.

## Networks in a reconstruction

A trained denoiser can replace a conventional proximal operator, providing an image-derived prior while retaining the MRI forward model and data-consistency update. End-to-end training requires differentiation of the reconstructed image with respect to the network parameters; PyTorch provides these gradients when all operators and solver steps support differentiation.

## Backward pass

PyTorch propagates the conjugate Wirtinger gradient, so the vector-Jacobian
product of $y = Ax$ is $A^H g$. For $x = (A^H A + \lambda I)^{-1} A^H y$ it is
$A (A^H A + \lambda I)^{-1} g$, one further solve. Here $g$ is the gradient of the loss with respect to the
output, $A$ the encoding and $\lambda \ge 0$ the Tikhonov weight. The result is exact for the solution of
the normal equations, with no gradient to the starting point or to the
operator's own data. The proximal iterations and ADMM are unrolled and record
every step. For a differentiable, converged fixed point $z^\star = \Phi(z^\star)$, implicit differentiation solves
$w = J^H w + g$, where $\Phi$ is one iteration, $z^\star$ its fixed point, $J$ the Jacobian of $\Phi$ at $z^\star$ and $w$ the adjoint state used to evaluate the gradient with respect to network weights.[^deq]

## Network placement

A plug-and-play denoiser can be trained separately on image pairs and incorporated into reconstructions with different sampling patterns. The stability and convergence of the resulting iteration depend on the denoiser and algorithm; a generic trained network is not necessarily a proximal operator.[^pnp] An unrolled
network, such as MoDL,[^modl] is trained through a fixed number of iterations
for a specified encoding and associated undersampling artefacts. Staged training initializes each stage with the parameters learned at the previous stage to reduce memory requirements.[^urman] Without fully sampled references, the acquired samples
$\Omega$ are partitioned into a reconstruction subset $\Theta$ and a held-out loss subset $\Lambda$, resampled at each training step.[^ssdu]

## Uncertainty calibration

The spread $s$ of repeated reconstructions, with dropout active, random sample
subsets or a random patch grid, measures one source of variability and is not
the error. On held-out images with references, $q$ is the empirical quantile
of $|x - x_\mathrm{ref}| / s$ at the requested coverage, and $q\,s$ provides an empirically calibrated error bound on comparable data. This is a marginal calibration, not a voxel-specific confidence guarantee; distribution shift and correlations between voxels can invalidate nominal coverage.[^conformal]

:::{note}
- {doc}`../api/learning`, {doc}`../api/priors` and {doc}`../api/interop`: the networks, the implicit prior and the deepinv adapter.
:::

:::{tip}
- {doc}`../auto_examples/06-learning/01-plug-and-play` and {doc}`../auto_examples/06-learning/02-modl-with-admm`: a pretrained denoiser in ADMM and FISTA, and an unrolled network trained end to end.
- {doc}`../auto_examples/09-learning-workflows/02-staged-training` and {doc}`../auto_examples/09-learning-workflows/03-self-supervised-training`: the three stages, and training without references.
- {doc}`../auto_examples/09-learning-workflows/05-uncertainty`: a calibrated spread.
:::

## References

[^deq]: Bai S, Kolter JZ, Koltun V. Deep equilibrium models. *Advances in Neural Information Processing Systems* 32:688–699 (2019). [arXiv:1909.01377](https://arxiv.org/abs/1909.01377)

[^pnp]: Venkatakrishnan SV, Bouman CA, Wohlberg B. Plug-and-play priors for model based reconstruction. *IEEE Global Conference on Signal and Information Processing* 945–948 (2013). [doi:10.1109/GlobalSIP.2013.6737048](https://doi.org/10.1109/GlobalSIP.2013.6737048)

[^modl]: Aggarwal HK, Mani MP, Jacob M. MoDL: model-based deep learning architecture for inverse problems. *IEEE Trans Med Imaging* 38(2):394–405 (2019). [doi:10.1109/TMI.2018.2865356](https://doi.org/10.1109/TMI.2018.2865356)

[^urman]: Urman Y, Nishimura M, Abraham DR, Cao X, Setsompop K. Fully 3D unrolled magnetic resonance fingerprinting reconstruction via staged pretraining and implicit gridding. *Magn Reson Med* 96(5):2516–2529 (2026). [doi:10.1002/mrm.70500](https://doi.org/10.1002/mrm.70500)

[^ssdu]: Yaman B, Hosseini SAH, Moeller S, Ellermann J, Ugurbil K, Akcakaya M. Self-supervised learning of physics-guided reconstruction neural networks without fully sampled reference data. *Magn Reson Med* 84(6):3172–3191 (2020). [doi:10.1002/mrm.28378](https://doi.org/10.1002/mrm.28378)

[^conformal]: Angelopoulos AN, Bates S. Conformal prediction: a gentle introduction. *Found Trends Mach Learn* 16(4):494–591 (2023). [doi:10.1561/2200000101](https://doi.org/10.1561/2200000101)
