"""BART's command line, served by this package.

``bartorch <command> ...`` takes the arguments ``bart <command> ...`` takes and
answers what it answers, so a script that calls ``bart`` runs unchanged against
``bartorch``.  Where :mod:`bartorch.apps` has the pipeline, the command line is
read into a Python call and the app runs; everywhere else the command itself
runs, in this process.  Either route writes the files the command writes, in
its layout and units; ``pics`` answers the command's bits, and ``mobafit`` and
``moba`` answer to the tolerance of a fit, because their apps fit BlochSim's
models rather than BART's.

An argument the reader does not express is not an error: the whole command line
goes to BART instead, which is what declared it.  The exception is ``pics -R H``
and ``-R N``, normalized iterative hard thresholding, which BART cannot run
either and which is refused.  An input file that is not
there is the one thing named here rather than by BART, so that it is reported
the same way whichever route would have served the command.
"""

from __future__ import annotations

import os
import sys

from bartorch import _call
from bartorch._catalogue import BART_VERSION, COMMANDS
from bartorch._dispatch import run_command
from bartorch._options import HELP_FLAGS, describe, options_by_name
from bartorch.cli._apps import ADAPTERS
from bartorch.cli._argv import Refused, Unsupported, parse

__all__ = ["main"]

_USAGE = """\
Usage: bartorch <command> [options] [arguments]
       bartorch <command> --help
       bartorch --list

BART {version}, in-process.  Every command below takes the arguments
`bart <command>` takes.
"""


def _commands() -> list[str]:
    """Every command this can run, which is every command BART builds."""
    return sorted(name for name in COMMANDS if name != "bart")


def _listing() -> str:
    lines = [_USAGE.format(version=BART_VERSION), "Commands"]
    names = _commands()
    width = max(len(name) for name in names) + 2
    for name in names:
        lines.append(f"    {name:<{width}}{_call.summary(COMMANDS[name])}")
    return "\n".join(lines) + "\n"


def _route(name: str, argv: list[str]) -> tuple[str, dict | None]:
    """Decide whether a command line runs as an app or as the BART command.

    The input files are read, since the decision depends on them: the axes a
    ``-R`` bitmask names depend on the image's rank, and the model
    ``mobafit`` and ``moba`` fit on the times given.

    Parameters
    ----------
    name : str
        BART command, such as ``'pics'``.
    argv : list of str
        Its arguments, without the command name.

    Returns
    -------
    where : {'app', 'command'}
        ``'command'`` when no app answers the command or the command line has
        an argument or a file the app does not take.
    plan : dict or None
        ``{'call': Call, 'outputs': [path, ...]}``: the app's arguments, with
        the inputs read, and the output files; ``None`` for ``'command'``.

    Raises
    ------
    Refused
        An argument neither route serves.
    """
    adapter = ADAPTERS.get(name)
    if adapter is None:
        return "command", None

    command = COMMANDS[name]
    try:
        options, files = parse(name, argv)
        required = sum(argument.required for argument in command.arguments)
        if not required <= len(files) <= len(command.arguments):
            raise Unsupported(f"{name} takes {len(command.arguments)} files, got {len(files)}")

        # BART fills its positional arguments in order, so the optional ones
        # a command line leaves out are the trailing ones.
        given = list(zip(files, command.arguments))
        inputs = [_read(path) for path, argument in given if argument.kind == "INFILE"]
        outputs = [path for path, argument in given if argument.kind == "OUTFILE"]
        # An option that names a file is an array like any other argument, so
        # it is loaded before the reader sees it.
        for keyword, values in options.items():
            option = options_by_name(name).get(keyword)
            if option is not None and option.kind == "INFILE":
                options[keyword] = [_read(path) for path in values]

        return "app", {"call": adapter(options, inputs, len(outputs)), "outputs": outputs}
    except (Unsupported, OSError, ValueError):
        # An argument the reader cannot express, or a file it cannot read, is
        # the command's to answer: it declared them, and its message is the
        # one a script expects.
        return "command", None


#: What an array argument may be written as, beyond the name itself: BART opens
#: a CFL pair, a RA file or a COO file under the bare name.
_SUFFIXES = ("", ".cfl", ".hdr", ".ra", ".coo")


def _missing(name: str, argv: list[str]) -> list[str]:
    """The input files this command line names and the filesystem does not have.

    Checked before either route runs: an app reads its inputs in Python, where
    a missing one is an exception rather than an exit code.
    """
    command = COMMANDS[name]
    try:
        options, files = parse(name, argv)
    except Unsupported:
        return []

    named = [
        path
        for path, argument in zip(files, command.arguments)
        if argument.kind in ("INFILE", "INOUTFILE")
    ]
    for keyword, values in options.items():
        option = options_by_name(name).get(keyword)
        if option is not None and option.kind in ("INFILE", "INOUTFILE"):
            named.extend(values)

    return [
        path
        for path in named
        if not path.startswith("-")
        and not any(os.path.exists(path + suffix) for suffix in _SUFFIXES)
    ]


def _read(path: str):
    """Read a CFL pair as a tensor in this package's C-order layout.

    Parameters
    ----------
    path : str
        File name without the ``.cfl``/``.hdr`` suffix.

    Returns
    -------
    torch.Tensor
        The array, with the shape of BART's dimensions reversed.
    """
    import numpy as np
    import torch

    from bartorch.io import readcfl

    return torch.as_tensor(np.ascontiguousarray(readcfl(path).T))


def _run_app(name: str, plan: dict) -> int:
    """Call the app and write what it returns."""
    from bartorch import apps
    from bartorch.io import writecfl

    call = plan["call"]
    answer = getattr(apps, name)(*call.arguments, **call.keywords)
    for path, array in zip(plan["outputs"], call.written(answer)):
        writecfl(path, array.detach().cpu().numpy().T)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one ``bartorch`` command line, the console entry point.

    Parameters
    ----------
    argv : list of str, default=None
        Command and arguments, as ``bart`` takes them; ``None`` reads
        ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit code: 0 on success, 1 for an unknown command, a missing input
        file, a refused argument or a failed command.

    Notes
    -----
    ``argv``: No arguments, ``--help`` or ``--list`` print the command list;
    ``--version`` prints BART's version; ``<command> --help`` prints the command's
    help.

    Examples
    --------
    >>> import contextlib, io
    >>> from bartorch.cli import main
    >>> with contextlib.redirect_stdout(io.StringIO()) as printed:
    ...     code = main(["--version"])
    >>> code, printed.getvalue().strip() == __import__("bartorch").bart_version()
    (0, True)
    """
    words = list(sys.argv[1:] if argv is None else argv)

    if not words or words[0] in HELP_FLAGS or words[0] == "--list":
        sys.stdout.write(_listing())
        return 0
    if words[0] in ("--version", "version"):
        sys.stdout.write(f"{BART_VERSION}\n")
        return 0

    name, rest = words[0], words[1:]
    if name not in COMMANDS:
        sys.stderr.write(f"bartorch: no command called {name!r}; bartorch --list has them\n")
        return 1
    if HELP_FLAGS.intersection(rest):
        # BART answers its own help by calling `exit`, which would take the
        # interpreter with it; the catalogue says the same thing.
        sys.stdout.write(describe(name))
        return 0

    absent = _missing(name, rest)
    if absent:
        for path in absent:
            sys.stderr.write(f"bartorch: {name}: no such input: {path}\n")
        return 1

    try:
        where, plan = _route(name, rest)
    except Refused as refusal:
        sys.stderr.write(f"bartorch: {name}: {refusal}\n")
        return 1
    if where == "app":
        return _run_app(name, plan)

    code, printed, failure = run_command([name, *rest])
    if printed:
        sys.stdout.write(printed)
    if failure.strip() and failure.strip() not in printed:
        sys.stderr.write(failure if failure.endswith("\n") else failure + "\n")
    # BART answers a failure with a negative code, which a shell reads as 255.
    return 0 if code == 0 else 1
