# Model-based command routing

The CLI routes `bartorch moba ...` and `bartorch mobafit ...` to {func}`~bartorch.apps.moba` and {func}`~bartorch.apps.mobafit` when all arguments and input arrays have a compatible app representation. Otherwise it executes the corresponding BART command. `cli._route` selects the implementation after reading the arrays; its adapters `_moba` and `_mobafit` are defined in `src/bartorch/cli/_apps.py`. An adapter raises `Unsupported` when any argument lacks a supported translation, rather than silently ignoring it.

## Agreement with the command

The apps use BlochSim signal models and bounded parameterizations. Their optimization differs from BART's; numerical agreement is evaluated to fitting tolerances rather than bitwise equality. The adapters convert named parameter maps to BART's output representation:

- relaxation rates in s⁻¹ from relaxation times in ms;
- parameter stacking along `COEFF_DIM`;
- command-specific data scaling (`--scale_data`, `--normalize_scaling`, `--scale_psf`), including normalization of coil images to norm 100 under `-G`.
 `tests/test_cli.py` defines the comparison tolerances.

When the coil sensitivities are estimated jointly, the measurements constrain the product of the image amplitude and coil sensitivities. The individual factors may differ by a smooth spatial function, so the tests compare their product.

## Models routed to the app

| Command | Flags | App model |
| --- | --- | --- |
| `mobafit` | `-T`, `-I`, `-L`, `-G` with `-m` 0, 1, 3 or 4, `-D`, `-M` with `--init` | Multi-echo decay, inversion recovery, Look-Locker recovery, water and fat, diffusion decay, Lorentzian lines |
| `moba` | `-T`, `-L` with `-l2` | Multi-echo decay, Look-Locker recovery |
| `moba` | `-P` with `-l2` | Look-Locker model in the flip angle, B1 under a Sobolev weighting |
| `moba` | `-G` with `-m` 0, 1, 3 or 4, without `-r` | Water and fat over the coil images, B0 under a Sobolev weighting |
| `moba` | `-D` with `-m` 6 or 7 | Inversion recovery of a multi-echo gradient-echo train |
| `moba` | `--bloch` with `-l2` | BlochSim FLASH or IR-FLASH simulation in `(R1, M0, R2, B1)` |

## Command lines sent to BART

| Argument | Reason |
| --- | --- |
| `-i` | Gauss–Newton iteration count for BART's scaled coefficients is not equivalent to the bounded app's iteration count |
| `moba -C` | FISTA or (with `-G`) CG iteration count; stopping criteria differ from the app |
| `moba` without `-l2` (`-l1`, the default) | Wavelet regularization of parameter maps is not implemented by the app |
| `-G -m 2` | Separate water and fat decay rates are not supported by the bounded fit |
| Any other `-m` | Model or coefficient layout not supported by the app |
| `moba -G -r` | Additional proximal iteration around the gradient-echo fit |
| `mobafit -P`, `--fB0-init`, `-M` without `--init`, initial values outside the model's parameter bounds, `--scale`, a covariance output | Unsupported option, absent default initialization, out-of-bounds initial values, unsupported preconditioning or unavailable covariance output |
| `--bloch` balanced SSFP, spin or spoke averaging, a slice profile, a held R1 or M0, a B1 map beside a fitted B1 | Unsupported sequence simulation or fixed parameter; a supplied B1 map is supported only when B1 is fixed |
| A trajectory (`-t`) | The adapters read Cartesian k-space only |
| An input the reader cannot load, or an array with more dimensions than BART has | Input error is handled by the BART command |

A missing input file is reported before either route runs (`cli._missing`),
so both execution paths produce the same missing-input diagnostic.
