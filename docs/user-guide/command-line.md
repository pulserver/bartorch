# Command line

The `bartorch` command accepts BART command-line syntax and operates on CFL files:

```sh
bartorch pics -l1 -r0.01 -i30 kspace sensitivities image
bartorch --list
```

Existing BART scripts can use `bartorch` in place of `bart`, or resolve `bart` to a symbolic link to the `bartorch` executable earlier in `PATH`. The commands that run
as {mod}`bartorch.apps` pipelines are listed in {doc}`../api/cli`.

