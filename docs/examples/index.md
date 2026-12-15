# Examples

Every example is executed when the documentation is built, so each figure and
number comes from the code on its page, and each page opens in Colab. The ideas
behind them are in {doc}`/explanations/index`; every function they call is in
{doc}`/api/index`.

## Course

{doc}`course`: eleven lessons, read in order, from a k-space tensor to a
learned reconstruction, through coil calibration, regularization, non-Cartesian
encoding and model-based mapping.

## Tours

{doc}`tours`: standalone examples beyond the Course (scanner-data corrections,
dynamic and quantitative workflows, training learned reconstructions), each
naming the lessons it assumes.

## Requirements

The scripts need a built `bartorch`, `brainweb-dl`, which downloads the
BrainWeb phantoms several examples build their images from, and `matplotlib`
and `cmap` for the figures:

```bash
pip install bartorch brainweb-dl matplotlib cmap
```

The learned-reconstruction lessons and tours also need `lightning`, `torchio`,
`monai` and `deepinv`, and the correction tours `PyHySCO`; the {doc}`course`
and {doc}`tours` pages name what each needs.

```{toctree}
:hidden:

course
tours
```
