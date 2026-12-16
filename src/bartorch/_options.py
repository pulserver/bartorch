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
    "pics": {
        "l": None,
        "r": "regularization",
        "R": None,
        "c": "real_constraint",
        "s": "step_size",
        "i": "maxiter",
        "t": "traj",
        "n": "no_cycle_spinning",
        "N": "overlapping_blocks",
        "g": "gpu",
        "p": "pattern",
        "b": "block_size",
        "e": "scale_step_by_eigenvalue",
        "H": "hogwild",
        "D": "admm_dynamic_step",
        "F": "fast",
        "J": "admm_residual_balancing",
        "T": "truth",
        "W": "warm_start",
        "d": "debug_level",
        "O": "reweighting_iterations",
        "o": "reweighting_strength",
        "u": "admm_rho",
        "C": "admm_cg_iterations",
        "q": "admm_cg_lambda",
        "f": "fov_fraction",
        "w": "data_scaling",
        "S": "rescale",
        "L": "batch_axes",
        "K": "random_shift",
        "B": "basis",
        "P": "basis_pursuit",
        "M": "multislice",
    },
    "nufft": {
        "a": "adjoint",
        "i": "inverse",
        "x": "image_shape",
        "d": None,
        "D": None,
        "t": "toeplitz",
        "r": "no_toeplitz",
        "c": "precondition",
        "l": "l2_regularization",
        "m": "maxiter",
        "P": "periodic",
        "s": "dft",
        "g": "gpu",
        "1": "no_oversampled_grid",
        "B": "basis",
        "p": "weights",
        "F": "field_map",
        "T": "time_map",
    },
    "nlinv": {
        "i": "iterations",
        "M": "alpha_min",
        "d": "debug_level",
        "c": "real",
        "N": "no_normalize",
        "m": "maps",
        "U": "no_combine_maps",
        "f": "fov_fraction",
        "p": "pattern",
        "t": "traj",
        "B": "basis",
        "I": "initial",
        "g": "gpu",
        "S": "rescale",
        "s": "constant_sensitivity_axes",
        "a": "sobolev_a",
        "b": "sobolev_b",
        "P": "psf_per_coil",
        "n": "non_cartesian",
        "w": "data_scaling",
    },
    "ecalib": {
        "t": "threshold",
        "c": "crop",
        "k": "kernel_size",
        "K": None,
        "r": "calib_size",
        "R": None,
        "m": "maps",
        "S": "soft_crop",
        "W": "soft_weight",
        "I": "intensity_correction",
        "1": "first_step_only",
        "P": "no_phase_rotation",
        "N": "phase_normalization",
        "A": "approximate_eigendecomposition",
        "O": None,
        "b": None,
        "V": None,
        "C": None,
        "g": "gpu",
        "p": None,
        "n": None,
        "v": "noise_variance",
        "a": "auto_threshold",
        "e": "split_axis",
        "d": "debug_level",
    },
    "phantom": {
        "k": "kspace",
        "x": "shape",
        "s": "coils",
        "t": "traj",
        "3": "three_dimensional",
        "2": "two_dimensional",
        "b": "basis_geometry",
        "r": "seed",
        "S": "output_coils",
        "c": None,
        "a": None,
        "m": None,
        "G": "geometric",
        "T": "tubes",
        "N": "random_tubes",
        "g": "geometry_index",
        "B": "bart_logo",
    },
    "traj": {
        "x": "readout",
        "y": "spokes",
        "z": "partitions",
        "d": "full_readout",
        "e": "echoes",
        "a": "acceleration",
        "t": "turns",
        "m": "multiband",
        "l": "aligned_partitions",
        "g": "golden_partitions",
        "r": "radial",
        "G": "golden",
        "H": "half_circle_golden",
        "s": "tiny_golden",
        "A": "rational_golden",
        "D": "full_circle",
        "o": "oversampling",
        "R": "rotation",
        "q": "delays",
        "Q": "delays_z",
        "O": "transverse_correction",
        "3": "three_dimensional",
        "c": "asymmetric",
        "E": "multi_echo",
        "C": "custom_angles",
        "V": "custom_delays",
    },
    "whiten": {
        "o": "matrix",
        "c": "covariance",
        "n": "normalize",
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


#: What replaces an option a command takes through a different argument.
_UNWORDED = {("pics", "R"): "regularizers", ("pics", "l"): "l1 or l2"}


def words_only(command: str, keywords) -> dict:
    """``keywords`` as a dict, refusing BART's option letters.

    Letters are the command line's; a Python call names every option in words.

    Raises
    ------
    TypeError
        If a keyword is the letter of an option, where the option has a word.
    """
    table = options_by_name(command)
    for key in keywords:
        option = table.get(key)
        if option is not None and key == option.short and keyword(command, option) != key:
            word = keyword(command, option) or _UNWORDED.get((command, key), "its own keyword")
            raise TypeError(
                f"{command}() takes {word}= for BART's -{key}; "
                "option letters are for the command line"
            )
        if option is not None and len(key) == 1 and keyword(command, option) == key:
            raise TypeError(f"{command}() has no worded keyword for -{key}")
    return dict(keywords)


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
