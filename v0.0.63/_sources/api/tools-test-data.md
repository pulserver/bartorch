# Test data

These basic generators are useful for reconstruction examples and numerical tests. They are not intended as a general-purpose simulation library. For differentiable MR signal simulation, see [BlochSim](https://pulserver.github.io/blochsim/latest/).

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.phantom` | Analytical phantom image or k-space, optionally with coil sensitivities or non-Cartesian sampling |
| {obj}`~bartorch.tools.traj` | Generate a basic Cartesian or radial sampling trajectory in grid units |

Additional BART generators are listed separately in {doc}`tools-compatibility`.