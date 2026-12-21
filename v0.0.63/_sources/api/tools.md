# Reconstruction tools

`bartorch.tools` provides building blocks for preparing measured data, calibrating reconstruction models and correcting artifacts. For complete reconstruction pipelines, see {doc}`apps`; for composable encodings, see {doc}`linop`; for iterative reconstruction, see {doc}`optim`.

```{eval-rst}
.. py:module:: bartorch.tools
.. currentmodule:: bartorch.tools
```

| Topic | Main tasks |
| --- | --- |
| {doc}`tools-coils` | Sensitivity estimation, virtual coils and noise prewhitening |
| {doc}`tools-parallel-imaging` | Cartesian GRAPPA, split-slice GRAPPA, SPIRiT, GROG, partial Fourier and k-space completion |
| {doc}`tools-sampling` | Sampling masks, trajectory correction, PSFs and dynamic data binning |
| {doc}`correct` | EPI, gradient nonlinearity, off-resonance, phase and bias-field corrections |
| {doc}`motion` | Navigator-based pose estimation, registration and shot-resolved reconstruction |
| {doc}`tools-image` | Resampling and quantitative evaluation |
| {doc}`tools-test-data` | Minimal phantom and trajectory generation |
| {doc}`tools-compatibility` | Secondary BART wrappers; not needed by most reconstruction pipelines |

Array shapes follow {doc}`../explanations/data-layout`. Axes are tensor indices, not BART bitmasks. Calls to embedded BART commands are not recorded by PyTorch autograd. Native operators and solvers have their own differentiation contracts.

The {doc}`CLI <cli>` supports BART command-line syntax independently of the Python API.

```{toctree}
:hidden:

tools-coils
tools-parallel-imaging
tools-sampling
correct
motion
tools-image
tools-test-data
tools-compatibility
```
