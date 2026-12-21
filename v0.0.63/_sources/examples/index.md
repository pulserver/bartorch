# Examples

The published gallery contains the results of executable examples. Each example is also available as a Colab notebook.

## Course

{doc}`course`: eleven sequential lessons covering Cartesian reconstruction, coil calibration, regularization, non-Cartesian reconstruction, quantitative mapping and learned reconstruction.

## Tours

{doc}`tours`: standalone applications to scanner-data corrections, dynamic and quantitative imaging, and learned reconstruction. Each lists its prerequisites.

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
