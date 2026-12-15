# Learned reconstruction

```{admonition} TL;DR
:class: tldr

- A denoiser replaces the proximal operator, in a plug-and-play solve or an unrolled network.
- Gradients pass through operators by their adjoints and through linear solves by one further solve.
```

A hand-written penalty captures only what fits in a formula, and its weight has to be tuned per protocol. A network trained on images can take the place of the proximal step instead, and a reconstruction becomes one layer of a trained model.

A reconstruction becomes part of a larger PyTorch computation in three ways: a
denoiser in place of a regularizer, an unrolled network trained through its
iterations, or a loss on the image differentiated with respect to the data.
The encoding, the data-consistency step and the iteration stay BART's; the
network replaces a proximal operator.

```{image} ../_static/figures/learned-memory.svg
:class: plot
:alt: Memory held for the backward pass against the number of iterations of a proximal-gradient iteration with a U-Net prior: linear end to end, constant with detach, with checkpointing and for the fixed point
```

Memory autograd holds once the forward pass has returned, for
{class}`~bartorch.optim.ISTBlock` with a U-Net in its proximal step
(`scripts/figures/learned.py`). End to end it grows with the iteration count;
`detach=True` keeps one iteration, `checkpoint=True` keeps the states between
iterations and recomputes one step during the backward pass, and
{class}`~bartorch.optim.FixedPoint` keeps one step at the fixed point.

## Networks in a reconstruction

A regularizer in a proximal iteration acts as a denoiser: the proximal operator
of a penalty maps a noisy image to a cleaner one. A trained network can take
that place, so the prior is learned from images instead of written as a
formula, while the encoding and the data-consistency step stay those of the
physics. Learning through the reconstruction needs gradients of the image with
respect to the network's weights, which PyTorch computes if every operator and
solver in the chain is differentiable.

## Backward pass

PyTorch propagates the conjugate Wirtinger gradient, so the vector-Jacobian
product of $y = Ax$ is $A^H g$. For $x = (A^H A + \lambda I)^{-1} A^H y$ it is
$A (A^H A + \lambda I)^{-1} g$, one further solve. Here $g$ is the gradient of the loss with respect to the
output, $A$ the encoding and $\lambda \ge 0$ the Tikhonov weight. The result is exact for the solution of
the normal equations, with no gradient to the starting point or to the
operator's own data. The proximal iterations and ADMM are unrolled and record
every step. At a fixed point $z^\star = \Phi(z^\star)$ the gradient solves
$w = J^H w + g$, where $\Phi$ is one iteration, $z^\star$ its fixed point, $J$ the Jacobian of $\Phi$ at $z^\star$ and $w$ the gradient passed back to the network's weights.[^deq]

## Network placement

A plug-and-play denoiser is trained once on image pairs and used for as many
iterations as convergence needs, for any sampling pattern.[^pnp] An unrolled
network, such as MoDL,[^modl] is trained through a fixed number of iterations
on the artefacts of one encoding; the three training stages, each starting
from the weights the previous one left, bound its memory.[^urman] Without fully sampled references, the acquired samples
$\Omega$ are split into $\Theta$, reconstructed from, and $\Lambda$, scored on,
with a new split at every step.[^ssdu]

## Uncertainty calibration

The spread $s$ of repeated reconstructions, with dropout active, random sample
subsets or a random patch grid, measures one source of variability and is not
the error. On held-out images with references, $q$ is the empirical quantile
of $|x - x_\mathrm{ref}| / s$ at the requested coverage, and $q\,s$ contains the
error at that rate on average over voxels of new images from the same
distribution.[^conformal]

Memory grows with unrolled iterations; detaching, checkpointing or a fixed point bound it.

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
