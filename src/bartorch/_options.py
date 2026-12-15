"""Python keywords for BART options, looked up in the catalogue.

A keyword is the option's long name with underscores for hyphens, or its letter
when it has none.  The command-line spelling is always looked up rather than
derived from the keyword, because BART's long names mix hyphens and
underscores.
"""

from __future__ import annotations

from functools import lru_cache

from bartorch._catalogue import BART_VERSION, COMMANDS, Option

__all__ = [
    "HELP_FLAGS",
    "WORDS",
    "describe",
    "flag_for",
    "keyword",
    "options_by_name",
    "python_name",
]

#: Flags BART answers with its usage and ``exit``, which in this process would
#: end the interpreter.  :func:`describe` answers from the catalogue instead.
HELP_FLAGS = frozenset({"-h", "--help", "-?"})


def python_name(option: Option) -> str:
    """The keyword an option is given in Python.

    The long name where BART has one, with hyphens made underscores because a
    hyphen cannot be a keyword; otherwise the single letter, which stays as it
    is -- ``-R`` and ``-r`` are different options in ``pics`` and lowering the
    case would collide them.
    """
    if option.long:
        return option.long.replace("-", "_")
    return option.short


#: The keyword a derived :mod:`bartorch.tools` wrapper takes for each option
#: BART names with a letter alone, by command and letter.  ``None`` leaves the
#: option out of the wrapper: a second letter BART keeps for the same setting
#: (``-K`` beside ``-k``), or a setting nothing in the command reads.  The
#: command line takes the letters.
WORDS: dict[str, dict[str, str | None]] = {
    "bin": {
        "l": "cluster_axis",
        "o": "reorder",
        "R": "respiratory_bins",
        "C": "cardiac_bins",
        "r": "respiratory_eigenvectors",
        "c": "cardiac_eigenvectors",
        "a": "moving_average",
        "A": "cardiac_moving_average",
        "O": "angle_offset",
        "x": "filtered_cardiac_eofs",
        "M": "amplitude",
    },
    "calmat": {
        "k": "kernel_size",
        "K": None,
        "r": "calib_size",
        "R": None,
        "C": "central_region",
    },
    "cc": {
        "p": "channels",
        "M": "matrix",
        "r": "calib_size",
        "R": None,
        "A": "all_data",
        "S": "svd",
        "G": "geometric",
        "E": "espirit",
    },
    "ccapply": {
        "p": "channels",
        "u": "inverse",
        "t": "no_readout_fft",
        "S": "svd",
        "G": "geometric",
        "E": "espirit",
        "A": "align_axis",
        "W": "whitening",
    },
    "coils": {
        "k": "kspace",
        "L": "legacy_fov",
        "n": "first_channels",
        "b": "channels",
        "t": "grid",
    },
    "ecaltwo": {
        "c": "crop",
        "m": "maps",
        "S": "soft_crop",
        "O": "no_orthogonal_iteration",
        "g": "gpu",
    },
    "estdelay": {
        "R": "ring",
        "p": "padding",
        "n": "intersecting_spokes",
        "r": "central_region",
        "B": "b0_eddy_currents",
    },
    "estvar": {"k": "kernel_size", "K": None, "r": "calib_size", "R": None},
    "fakeksp": {"r": "replace_measured"},
    "grid": {"k": "kspace", "t": "traj", "D": "size", "T": "time_points"},
    "homodyne": {
        "r": "ramp_offset",
        "I": "image_domain",
        "C": "clear_unacquired",
        "P": "phase_reference",
        "n": "uncentred",
    },
    "lrmatrix": {
        "d": "decompose",
        "i": "maxiter",
        "m": "matrix_axes",
        "f": "multiscale_axes",
        "j": "block_scaling",
        "k": "min_block_size",
        "N": "noise_scale",
        "s": "sparse",
        "l": "llr_block_size",
        "o": "denoised",
        # `remove_mean` is stored by `lrthresh_create` and read nowhere.
        "u": None,
        "v": None,
        "H": "hogwild",
        "p": "rho",
        "n": "no_randshift",
    },
    "morphop": {
        "e": "erosion",
        "d": "dilation",
        "o": "opening",
        "c": "closing",
        "s": "skeleton",
        "l": "label",
        "B": "ball",
    },
    "ncalib": {
        "g": "gpu",
        "t": "traj",
        "p": "pattern",
        "B": "basis",
        "r": "calib_size",
        "i": "newton_steps",
        "M": "alpha_min",
        "a": "sobolev_a",
        "b": "sobolev_b",
        "c": "sobolev_c",
        "w": "scaling",
        "o": "oversampled_coils",
        "N": "normalize",
        "m": "maps",
    },
    "noise": {"s": "seed", "S": "spike", "r": "real", "n": "variance"},
    "pattern": {"s": "squash_axes"},
    "phasepole": {
        "c": "curl_map",
        "w": "weighting_map",
        "a": "averaged_curl_map",
        "t": "threshold",
        "d": "diameter",
        "n": "normal_axis",
    },
    "poisson": {
        "Y": "size_y",
        "Z": "size_z",
        "y": "acceleration_y",
        "z": "acceleration_z",
        "C": "calib_size",
        "v": "variable_density",
        "V": "density_variation",
        "e": "elliptical",
        "D": "min_distance",
        "T": "frames",
        "m": "positions",
        "R": "random_points",
        "s": "seed",
    },
    "rmfreq": {"N": "harmonics", "M": "modulation"},
    "sake": {"i": "iterations", "s": "subspace_size", "o": "lambda_"},
    "ssa": {
        "w": "window",
        "z": "no_zeropad",
        "m": "remove_mean",
        "n": "normalize",
        "r": "rank",
        "g": "group",
    },
    "trajcor": {"q": "delays", "V": "delay_table", "O": "transverse"},
    "upat": {
        "Y": "size_y",
        "Z": "size_z",
        "y": "undersampling_y",
        "z": "undersampling_z",
        "c": "centre",
    },
    "walsh": {"r": "calib_size", "R": None, "b": "block_size", "B": None},
    "wavepsf": {
        "c": "cosine",
        "x": "readout_points",
        "y": "phase_points",
        "r": "phase_resolution",
        "a": "readout_duration",
        "t": "dwell_time",
        "g": "max_gradient",
        "s": "max_slew",
        "n": "cycles",
    },
}


def keyword(command: str, option: Option) -> str | None:
    """The keyword a derived wrapper of ``command`` takes for ``option``; None if it takes none.

    :data:`WORDS` where it names the option, otherwise :func:`python_name`.
    """
    words = WORDS.get(command, {})
    if not option.long and option.short in words:
        return words[option.short]
    return python_name(option)


@lru_cache(maxsize=None)
def options_by_name(name: str) -> dict[str, Option]:
    """Every option of one command, by the keyword it is given in Python.

    A command whose long and short names collide -- one option called ``e``
    and another called ``e`` the long way -- keeps both, the long one under
    its own name and the short one under the letter, because the letter is
    always available as a fallback.
    """
    command = COMMANDS.get(name)
    if command is None:
        return {}
    table: dict[str, Option] = {}
    for option in command.options:
        table.setdefault(python_name(option), option)
        word = keyword(name, option)
        if word is not None:
            table.setdefault(word, option)
    # The letter is a second way in wherever it is not already taken.
    for option in command.options:
        if option.short:
            table.setdefault(option.short, option)
    return table


def flag_for(command: str, keyword: str) -> str | None:
    """BART's spelling of the option ``keyword`` names, or None if the catalogue has none."""
    option = options_by_name(command).get(keyword)
    return option.flag if option is not None else None


def check(command: str, keywords) -> None:
    """Raise ValueError for an option ``command`` does not have, before BART sees it.

    BART answers an unknown option with ``error``, after which the next call into
    the library spins.  A command with no catalogue entry is not checked.
    """
    known = options_by_name(command)
    if not known:
        return
    for keyword in keywords:
        if keyword in known:
            continue
        # `R_1` and `R_2` are both `-R`; `flag_3` is `-3`.
        stem, _, suffix = keyword.rpartition("_")
        if stem and suffix.isdigit() and (stem in known or stem == "flag"):
            continue
        near = _closest(keyword, known)
        suggestion = f"; did you mean {near}=?" if near else ""
        raise ValueError(
            f"bart {command} has no option called {keyword!r}{suggestion}  "
            f"bartorch._options.describe({command!r}) lists the ones it has."
        )


def _closest(keyword: str, known: dict[str, Option]) -> str | None:
    import difflib

    matches = difflib.get_close_matches(keyword, [k for k in known if len(k) > 1], n=1)
    return matches[0] if matches else None


def describe(name: str) -> str:
    """What ``bart <name> -h`` prints, from the catalogue.

    BART's own help ends in ``exit``, which in this process would end the
    interpreter.

    Parameters
    ----------
    name : str
        A BART command.

    Returns
    -------
    str
        Its description, the arrays and values it takes, and every option with both
        spellings and BART's one-line description.

    Examples
    --------
    >>> print(describe("pics"))
    pics -- Parallel-imaging compressed-sensing reconstruction.
    ...
    """
    command = COMMANDS.get(name)
    if command is None:
        raise KeyError(f"BART {BART_VERSION} has no command called {name!r}")

    lines = [f"{command.name} -- {command.help.strip()}", ""]

    if command.inputs or command.values:
        lines.append("Takes")
        for argument in command.arguments:
            if argument.kind == "OUTFILE":
                continue
            what = "array" if argument.is_array else argument.kind.lower()
            tail = "" if argument.required else "  (optional)"
            lines.append(f"    {argument.name:<24}{what}{tail}")
        lines.append("")
    if command.outputs:
        lines.append("Returns")
        for argument in command.outputs:
            lines.append(f"    {argument.name:<24}array")
        lines.append("")

    choices = command.choices()
    grouped = {id(o) for arms in choices.values() for o in arms}
    if command.options:
        lines.append("Options")
        for option in command.options:
            if id(option) in grouped:
                continue
            lines.append(f"    {_spelling(name, option):<28}{option.help.strip()}")
        for arms in choices.values():
            names = ", ".join(str(keyword(name, o)) for o in arms)
            lines.append(f"    one of: {names}")
            for option in arms:
                lines.append(f"        {_spelling(name, option):<24}{option.help.strip()}")
    return "\n".join(lines).rstrip() + "\n"


def _spelling(command: str, option: Option) -> str:
    """How an option is written in Python, with the value it takes.

    The letter is shown beside a word, because that letter is what BART's own
    documentation, the command line and everyone's scripts use.
    """
    written = keyword(command, option) or python_name(option)
    if option.takes_value:
        written += f"={option.arg or 'value'}"
    if option.short and written != option.short:
        written += f"  (-{option.short})"
    return written
