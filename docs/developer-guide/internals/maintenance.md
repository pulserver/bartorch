# Maintenance

## Generated files

| File | Generator | Regression test |
| --- | --- | --- |
| `src/bartorch/_abi.py` | `python scripts/gen_abi.py`, from `src/csrc/include/bartorch.h` | `tests/test_abi.py` |
| `src/bartorch/_catalogue.py` | `python scripts/gen_catalogue.py`, from BART's command declarations | `tests/test_catalogue.py` |
| Logo, mark, architecture and encoding figures in `docs/_static/` | `python scripts/make_artwork.py` | None |
| Plots in `docs/_static/figures/` | `python scripts/make_figures.py [module]`, from `scripts/figures/` | None |

`run_tests.sh` regenerates both Python files before the suite.  The logo's
sources and their terms are listed in {doc}`../../misc/license`.  The
documentation's build products, `docs/generated/`, `docs/api_objects.rst`,
`docs/auto_examples/` and the PDF manual, are not tracked;
`./scripts/build_docs.sh --clean` removes them.

## Published documentation

The documentation workflow publishes to `gh-pages`.

| Directory | Source |
| --- | --- |
| `latest` | Main branch |
| `vX.Y.Z` | Release tag |
| `stable` | Most recent release |

`scripts/publish_docs.py` maintains the version directories and `versions.json`. The root redirects to `stable`, or to `latest` before the first release.

## BART submodule updates

`external/bart` pins a revision of the downstream fork `pulserver/bart`
({doc}`bart-fork`). Update the pin in a dedicated change: sync the fork, update the
submodule pointer, run `python scripts/gen_catalogue.py`, and review the
resulting API differences.  `tests/test_tools.py` requires every BART command
to be wrapped by hand, generated into {mod}`bartorch.tools`, or listed as
private with a reason in `src/bartorch/_coverage.py`.

## FINUFFT submodule updates

`external/finufft` pins an unmodified upstream FINUFFT commit. Update it in a dedicated change: choose a commit whose upstream CI passed, update the
submodule pointer, record the commit and the reason in the pull request, and
run the suite on every platform.  `tests/test_finufft.py` compares the transform with explicit discrete Fourier sums and BART gridding. Submit FINUFFT fixes upstream rather than editing the submodule.
