# Additional BART wrappers

The following Python wrappers are available for compatibility or specialized testing. They are not required to construct the normal reconstruction pipeline. For scripting BART commands, prefer the {doc}`cli`.

## Synthetic data and sampling patterns

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.coils` | Generate analytical coil sensitivity maps |
| {obj}`~bartorch.tools.fakeksp` | Synthesize k-space from an image and coil sensitivities, optionally preserving measured samples |
| {obj}`~bartorch.tools.noise` | Add complex Gaussian noise |
| {obj}`~bartorch.tools.grid` | Generate Cartesian coordinate grids |
| {obj}`~bartorch.tools.poisson` | Generate a Poisson-disc sampling mask |
| {obj}`~bartorch.tools.upat` | Generate a regularly undersampled mask with an autocalibration region |
| {obj}`~bartorch.tools.raga` | Generate rational golden-angle radial ordering indices |

## Mask processing

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.morphop` | Binary mask morphology and connected-component labeling |
