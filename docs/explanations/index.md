# Explanations

bartorch reconstructs an image as the minimizer of an objective: a data term built from the encoding operator, which predicts the acquired samples from an image, plus penalties that encode what is known about the image. The operators, penalties and solvers are BART's, called on PyTorch tensors on the CPU or a CUDA device. Nonlinear models add coil maps or relaxation times as unknowns, and a trained network can replace a penalty. The pages below follow one acquisition through these steps: an axial slice of a numerical phantom from 8 coils on a $256\times 256$ matrix, sampled at every fourth phase-encoding line plus 24 calibration lines, with noise.

| Page | Question it answers |
| --- | --- |
| {doc}`data-layout` | How are the slice's k-space, trajectory and image held as tensors? |
| {doc}`encoding` | Why does the zero-filled slice fold, and which model predicts its samples from an image? |
| {doc}`non-cartesian` | What changes in that model when the slice is sampled along radial spokes? |
| {doc}`regularizers` | The model does not determine the image at four-fold undersampling: what else is known about it? |
| {doc}`operator-algebra` | How are the encoding and the transforms of the penalties combined into one objective? |
| {doc}`solvers` | Which algorithm minimizes that objective? |
| {doc}`step-size` | How are the step size and the weight of each penalty set? |
| {doc}`execution-model` | Where does each call run, on the CPU or a CUDA device? |
| {doc}`performance` | What sets the speed and the accuracy of that call? |
| {doc}`nonlinear` | What if the coil maps or the relaxation times are unknown too? |
| {doc}`learned-reconstruction` | Can a trained network replace the hand-written penalty? |

```{toctree}
:hidden:

data-layout
encoding
non-cartesian
regularizers
operator-algebra
solvers
step-size
execution-model
performance
nonlinear
learned-reconstruction
```
