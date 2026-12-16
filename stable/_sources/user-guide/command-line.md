# Command line

The `bartorch` command takes the command lines of BART's `bart` executable and
operates on CFL files:

```sh
bartorch pics -l1 -r0.01 -i30 kspace sensitivities image
bartorch --list
```

A script written for `bart` runs with the command name replaced, or with a
`bart` symbolic link to `bartorch` earlier on the `PATH`. The commands that run
as {mod}`bartorch.apps` pipelines are listed in {doc}`../api/cli`.

