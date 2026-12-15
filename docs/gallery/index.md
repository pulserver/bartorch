# Examples

Executed when the documentation is built: every figure and number comes from
the code on the page. Each page has an *Open in
Colab* button, so you need nothing but a browser to run it.
The ideas behind them are in {doc}`/explanations/index`, and every function they
call is in {doc}`/api/index`.

## Course

Eleven lessons from a k-space tensor to a learned reconstruction, read in
order: {doc}`course`.

## Tours

Sixteen standalone examples, in three groups (acquisition and corrections,
dynamic and quantitative workflows, learning workflows). Each names the lessons
it assumes: {doc}`tours`.

## Requirements

The scripts need a built `bartorch`, `brainweb-dl`, which
downloads the BrainWeb phantoms several examples build their images from, and
`matplotlib` and `cmap` for the figures:

```bash
pip install bartorch brainweb-dl matplotlib cmap
```

The learned-regularization lessons and tours additionally require `lightning`,
`torchio`, `monai` and `deepinv`, and the corrections tours
`PyHySCO`; the {doc}`course` and {doc}`tours` pages name what each needs.

```{toctree}
:hidden:

course
tours
```
