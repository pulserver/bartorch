"""ISMRMRD raw data, from a file or a stream, read into k-space tensors."""

from __future__ import annotations

from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
import torch

from ._geometry import mrd_affine

#: Loop counters that become k-space axes when the header states more than one
#: position along them, outermost first.  ``segment`` indexes part of one
#: readout train, not an image, and is not among them.
LOOP_COUNTERS = ("repetition", "phase", "slice", "contrast", "set", "average")

# ISMRMRD acquisition flags, as the 1-based bit positions the standard numbers them.
_NOISE = 19
_CALIBRATION = (20, 21)  # IS_PARALLEL_CALIBRATION, ..._AND_IMAGING
_SKIPPED = (
    17,  # IS_NAVIGATION_DATA
    18,  # IS_PHASECORR_DATA
    23,  # IS_SURFACECOILCORRECTIONSCAN_DATA
    24,  # IS_SURFACECOILCORRECTIONSCAN_DATA_AND_IMAGING
    25,  # IS_RTFEEDBACK_DATA
    26,  # IS_HPFEEDBACK_DATA
    28,  # IS_DUMMYSCAN_DATA
)

_TRAJECTORY_UNITS = (None, "grid", "1/m", "fraction")


class MrdRaw(NamedTuple):
    """The imaging readouts of one encoding space, placed by their counters.

    What :func:`read_mrd` and :func:`read_mrd_stream` return.

    Parameters
    ----------
    kspace : torch.Tensor
        ``complex64`` ``(*loops, coils, [partitions,] phase_encodes, readout)``,
        zero where nothing was acquired.
    mask : torch.Tensor
        ``bool``, ``kspace`` without its coil axis: every placed sample.
    reference : torch.Tensor
        ``bool``, as ``mask``: the samples of parallel-imaging calibration readouts.
    trajectory : torch.Tensor or None
        ``float32``, ``mask``'s shape with ``(kx, ky, kz)`` last; components a
        readout does not carry are zero.  ``None`` when no readout carries one.
    noise : torch.Tensor or None
        ``complex64`` ``(coils, samples)``, the noise readouts side by side.
    axes : tuple of str
        Name of each axis of ``kspace``: the counter names, ``"coil"``,
        ``"partition"``, ``"phase_encode"``, ``"readout"``.
    affine : torch.Tensor or None
        ``float64`` ``(4, 4)``, voxel indices ``(x, y, z)`` of the header's
        reconstructed matrix to RAS millimetres; ``None`` without orientation.
    header : ismrmrd.xsd.ismrmrdHeader
        The parsed header.
    readouts : dict of str to torch.Tensor
        One row per placed readout, in file order: counters, flags, time
        stamps, dwell, centre sample, position and directions (patient frame, mm).

    Examples
    --------
    >>> import ismrmrd, numpy as np
    >>> from bartorch import io
    >>> xsd = ismrmrd.xsd
    >>> space = xsd.encodingSpaceType(
    ...     matrixSize=xsd.matrixSizeType(x=16, y=4, z=1),
    ...     fieldOfView_mm=xsd.fieldOfViewMm(x=256.0, y=64.0, z=5.0),
    ... )
    >>> limits = xsd.encodingLimitsType(
    ...     kspace_encoding_step_1=xsd.limitType(minimum=0, maximum=3, center=2)
    ... )
    >>> larmor = xsd.experimentalConditionsType(H1resonanceFrequency_Hz=127_700_000)
    >>> header = xsd.ismrmrdHeader(
    ...     experimentalConditions=larmor,
    ...     encoding=[xsd.encodingType(
    ...     encodedSpace=space, reconSpace=space, encodingLimits=limits,
    ...     trajectory=xsd.trajectoryType("cartesian"),
    ... )])
    >>> acquisitions = []
    >>> for line in range(4):
    ...     acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 16), np.complex64))
    ...     acquisition.idx.kspace_encode_step_1 = line
    ...     acquisitions.append(acquisition)
    >>> raw = io.read_mrd_stream(header, acquisitions)
    >>> raw.axes, tuple(raw.kspace.shape)
    (('coil', 'phase_encode', 'readout'), (2, 4, 16))
    """

    kspace: torch.Tensor
    mask: torch.Tensor
    reference: torch.Tensor
    trajectory: torch.Tensor | None
    noise: torch.Tensor | None
    axes: tuple[str, ...]
    affine: torch.Tensor | None
    header: Any
    readouts: dict[str, torch.Tensor]


def read_mrd(
    path: str,
    *,
    encoding: int = 0,
    group: str = "dataset",
    trajectory_units: str | None = None,
) -> MrdRaw:
    """Read the readouts of one encoding space of an ISMRMRD HDF5 file.

    Each imaging and calibration readout is placed where its
    ``kspace_encode_step_1``, ``kspace_encode_step_2`` and loop counters say it
    belongs; a readout shorter than the others is right-aligned, where a partial
    echo's samples belong.  Noise readouts are returned apart; navigator,
    phase-correction, dummy-scan, feedback and surface-coil readouts are not
    read.

    Parameters
    ----------
    path : str
        The ``.h5`` file.
    encoding : int, default=0
        Encoding space to read, as the readouts' ``encoding_space_ref`` names it.
    group : str, default="dataset"
        HDF5 group holding the header and the readouts.
    trajectory_units : {None, "grid", "1/m", "fraction"}, default=None
        Units of the stored trajectory, ``"1/m"`` or ``"fraction"``, converted
        to grid units; ``None`` returns it as stored.

    Returns
    -------
    MrdRaw
        ``kspace`` ``(*loops, coils, [partitions,] phase_encodes, readout)``
        with its mask, trajectory, noise, axis names, affine and header.

    Raises
    ------
    ValueError
        If the file has no header, the header has no such encoding space, no
        readout belongs to it, or a counter runs past the extent the header
        states.
    ImportError
        If ``h5py`` or ``ismrmrd`` is not installed.

    Notes
    -----
    ``trajectory_units``: ``None`` returns the trajectory as stored: ISMRMRD does
    not fix its units.

    The returned k-space is zero where nothing was acquired. For a non-Cartesian space
    the phase encodes are the shots and the readout the samples of each, which is
    how :class:`~bartorch.linop.NoncartesianSense` takes them; the shots and
    partitions number what the header's encoding limits state, or where it states
    none, what the readouts' counters reach, and never the encoded matrix, which is
    the image's. :class:`MrdRaw` lists the other fields.

    Examples
    --------
    >>> import ismrmrd, numpy as np
    >>> from bartorch import io
    >>> xsd = ismrmrd.xsd
    >>> space = xsd.encodingSpaceType(
    ...     matrixSize=xsd.matrixSizeType(x=16, y=4, z=1),
    ...     fieldOfView_mm=xsd.fieldOfViewMm(x=256.0, y=64.0, z=5.0),
    ... )
    >>> lines = xsd.limitType(minimum=0, maximum=3, center=2)
    >>> limits = xsd.encodingLimitsType(kspace_encoding_step_1=lines)
    >>> larmor = xsd.experimentalConditionsType(H1resonanceFrequency_Hz=127_700_000)
    >>> header = xsd.ismrmrdHeader(
    ...     experimentalConditions=larmor,
    ...     encoding=[xsd.encodingType(
    ...     encodedSpace=space, reconSpace=space, encodingLimits=limits,
    ...     trajectory=xsd.trajectoryType("cartesian"),
    ... )])
    >>> acquisitions = []
    >>> for line in range(4):
    ...     acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 16), np.complex64))
    ...     acquisition.idx.kspace_encode_step_1 = line
    ...     acquisitions.append(acquisition)
    >>> import os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "raw.h5")
    >>> dataset = ismrmrd.Dataset(path, "dataset", create_if_needed=True)
    >>> dataset.write_xml_header(xsd.ToXML(header))
    >>> for acquisition in acquisitions:
    ...     dataset.append_acquisition(acquisition)
    >>> dataset.close()
    >>> io.read_mrd(path).axes
    ('coil', 'phase_encode', 'readout')
    """
    _check_units(trajectory_units)
    header, records = _load(path, group)
    return _assemble(header, records, encoding, trajectory_units, path)


def read_mrd_stream(
    header,
    acquisitions,
    *,
    encoding: int = 0,
    trajectory_units: str | None = None,
) -> MrdRaw:
    """Read the readouts of one encoding space of an MRD stream, as :func:`read_mrd` reads a file's.

    A stream is what a scanner sends a reconstruction: the XML header, then
    one acquisition per readout, each with its samples, its trajectory and
    its counters.  The readouts are placed, and the noise readouts set apart,
    exactly as :func:`read_mrd` does for the same readouts in a file.

    Parameters
    ----------
    header : str or ismrmrd.xsd.ismrmrdHeader
        The stream's XML header, as text or as ``ismrmrd`` parses it.
    acquisitions : iterable of ismrmrd.Acquisition
        The stream's acquisitions, in the order they arrived.
    encoding : int, default=0
        Encoding space to read, as the readouts' ``encoding_space_ref`` names it.
    trajectory_units : {None, "grid", "1/m", "fraction"}, default=None
        Units the stream's trajectories are in, as :func:`read_mrd` takes them.

    Returns
    -------
    MrdRaw
        As :func:`read_mrd` returns it.

    Raises
    ------
    ValueError
        If the header has no such encoding space, the stream holds no readout
        or none belongs to the space, or a counter runs past the extent the
        header states.
    ImportError
        If ``ismrmrd`` is not installed.

    Examples
    --------
    >>> import ismrmrd, numpy as np
    >>> from bartorch import io
    >>> xsd = ismrmrd.xsd
    >>> space = xsd.encodingSpaceType(
    ...     matrixSize=xsd.matrixSizeType(x=16, y=4, z=1),
    ...     fieldOfView_mm=xsd.fieldOfViewMm(x=256.0, y=64.0, z=5.0),
    ... )
    >>> lines = xsd.limitType(minimum=0, maximum=3, center=2)
    >>> limits = xsd.encodingLimitsType(kspace_encoding_step_1=lines)
    >>> larmor = xsd.experimentalConditionsType(H1resonanceFrequency_Hz=127_700_000)
    >>> header = xsd.ismrmrdHeader(
    ...     experimentalConditions=larmor,
    ...     encoding=[xsd.encodingType(
    ...     encodedSpace=space, reconSpace=space, encodingLimits=limits,
    ...     trajectory=xsd.trajectoryType("cartesian"),
    ... )])
    >>> acquisitions = []
    >>> for line in range(4):
    ...     acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 16), np.complex64))
    ...     acquisition.idx.kspace_encode_step_1 = line
    ...     acquisitions.append(acquisition)
    >>> raw = io.read_mrd_stream(header, acquisitions)
    >>> raw.axes, tuple(raw.kspace.shape)
    (('coil', 'phase_encode', 'readout'), (2, 4, 16))
    """
    _check_units(trajectory_units)
    hdf5 = import_module("ismrmrd.hdf5")
    if isinstance(header, (str, bytes)):
        text = header.decode() if isinstance(header, bytes) else header
        header = import_module("ismrmrd.xsd").CreateFromDocument(text)
    acquisitions = list(acquisitions)
    if not acquisitions:
        raise ValueError("the stream holds no readouts")
    records = np.empty(len(acquisitions), dtype=hdf5.acquisition_dtype)
    for i, acquisition in enumerate(acquisitions):
        records["head"][i] = np.frombuffer(acquisition.getHead(), hdf5.acquisition_header_dtype)[0]
        records["data"][i] = acquisition.data.astype(np.complex64).view(np.float32).ravel()
        records["traj"][i] = acquisition.traj.astype(np.float32).ravel()
    return _assemble(header, records, encoding, trajectory_units, "the stream")


def _check_units(trajectory_units: str | None) -> None:
    if trajectory_units not in _TRAJECTORY_UNITS:
        raise ValueError(
            f"trajectory_units must be one of {_TRAJECTORY_UNITS}, got {trajectory_units!r}"
        )


def _assemble(
    header: Any, records: np.ndarray, encoding: int, trajectory_units: str | None, source: str
) -> MrdRaw:
    """Place the readout records of one encoding space, as both readers return them."""
    space = _space(header, encoding)
    head = records["head"]
    flags = head["flags"].astype(np.uint64)
    rows = np.flatnonzero(_placed(flags, head["encoding_space_ref"], encoding))
    if rows.size == 0:
        raise ValueError(f"{source} holds no imaging readouts in encoding space {encoding}")

    layout = _layout(space, head[rows])
    counters = _counters(layout, head["idx"][rows], encoding)
    calibration = np.zeros(rows.size, bool)
    for bit in _CALIBRATION:
        calibration |= _is_set(flags[rows], bit)
    kspace, mask, reference, trajectory = _place(layout, records[rows], counters, calibration)

    if trajectory is not None and trajectory_units in ("1/m", "fraction"):
        scale = space["fov_m"] if trajectory_units == "1/m" else space["matrix"]
        if scale is None:
            raise ValueError(
                f"encoding space {encoding} states no field of view to scale the trajectory by"
            )
        trajectory *= np.asarray(scale, np.float32)

    readouts = _readouts(head[rows])
    return MrdRaw(
        kspace=torch.from_numpy(kspace),
        mask=torch.from_numpy(mask),
        reference=torch.from_numpy(reference),
        trajectory=None if trajectory is None else torch.from_numpy(trajectory),
        noise=_noise(records[np.flatnonzero(_is_set(flags, _NOISE))]),
        axes=layout["axes"],
        affine=mrd_affine(space, readouts),
        header=header,
        readouts=readouts,
    )


def _load(path: str, group: str) -> tuple[Any, np.ndarray]:
    """The parsed header and the readout records of one group of an ISMRMRD file."""
    h5py = import_module("h5py")
    xsd = import_module("ismrmrd.xsd")
    with h5py.File(path, "r") as file:
        if group not in file or "xml" not in file[group]:
            raise ValueError(f"{path} has no ISMRMRD header in group {group!r}")
        document = file[group]["xml"][0]
        records = file[group]["data"][:] if "data" in file[group] else None
    if records is None or len(records) == 0:
        raise ValueError(f"{path} holds no readouts")
    if isinstance(document, bytes):
        document = document.decode()
    return xsd.CreateFromDocument(document), records


def _placed(flags: np.ndarray, spaces: np.ndarray, encoding: int) -> np.ndarray:
    """Readouts of ``encoding`` that are imaging or calibration data."""
    placed = spaces == encoding
    for bit in (_NOISE, *_SKIPPED):
        placed &= ~_is_set(flags, bit)
    return placed


def _layout(space: dict[str, Any], head: np.ndarray) -> dict[str, Any]:
    """Axes of the k-space the readouts are placed into, and the extent of each.

    The loop counters come first, then the channels, then the partitions when
    there is more than one and the phase encodes, then the readout, sized by
    the longest readout.  A placement axis the space leaves unsized reaches as
    far as the readouts' counter along it.
    """
    loops = [(name, extent) for name, extent in space["extents"] if name in LOOP_COUNTERS]
    inner = [
        (name, extent or int(head["idx"][_COUNTER_FIELD[name]].max()) + 1)
        for name, extent in space["extents"]
        if name not in LOOP_COUNTERS
    ]
    inner = [(name, extent) for name, extent in inner if extent > 1 or name == "phase_encode"]
    return {
        "loops": loops,
        "inner": inner,
        "channels": int(head["active_channels"].max()),
        "readout": max(space["readout"], int(head["number_of_samples"].max())),
        "axes": (*(n for n, _ in loops), "coil", *(n for n, _ in inner), "readout"),
    }


def _counters(layout: dict[str, Any], idx: np.ndarray, encoding: int) -> np.ndarray:
    """``(readouts, axes)`` position of each readout along the loop and placement axes."""
    columns = []
    for name, extent in (*layout["loops"], *layout["inner"]):
        field = _COUNTER_FIELD.get(name, name)
        values = idx[field].astype(np.int64)
        if values.size and (values.min() < 0 or values.max() >= extent):
            raise ValueError(
                f"a readout has {field}={int(values.max())}, past the {extent} {name} "
                f"positions encoding space {encoding} states"
            )
        columns.append(values)
    return np.stack(columns, axis=1) if columns else np.zeros((idx.size, 0), np.int64)


def _place(
    layout: dict[str, Any], records: np.ndarray, where: np.ndarray, calibration: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Place each readout's samples, right-aligned, and its trajectory, if it carries one."""
    outer = tuple(extent for _, extent in layout["loops"])
    inner = tuple(extent for _, extent in layout["inner"])
    readout = layout["readout"]
    kspace = np.zeros((*outer, layout["channels"], *inner, readout), np.complex64)
    mask = np.zeros((*outer, *inner, readout), bool)
    reference = np.zeros_like(mask)
    trajectory = None
    loops = len(outer)
    for record, position, calibrating in zip(records, where, calibration):
        head = record["head"]
        samples, coils = int(head["number_of_samples"]), int(head["active_channels"])
        position = tuple(int(v) for v in position)
        span = slice(readout - samples, readout)
        data = record["data"].view(np.complex64).reshape(coils, samples)
        kspace[(*position[:loops], slice(0, coils), *position[loops:], span)] = data
        mask[(*position, span)] = True
        reference[(*position, span)] = calibrating
        dimensions = int(head["trajectory_dimensions"])
        if dimensions:
            if trajectory is None:
                trajectory = np.zeros((*mask.shape, 3), np.float32)
            points = record["traj"].reshape(samples, dimensions)[:, :3]
            trajectory[(*position, span, slice(0, points.shape[1]))] = points
    return kspace, mask, reference, trajectory


def _noise(records: np.ndarray) -> torch.Tensor | None:
    """Noise readouts side by side, ``(coils, samples)``."""
    if records.size == 0:
        return None
    blocks = [
        record["data"]
        .view(np.complex64)
        .reshape(int(record["head"]["active_channels"]), int(record["head"]["number_of_samples"]))
        for record in records
    ]
    return torch.from_numpy(np.concatenate(blocks, axis=1))


#: The MRD counter each placement axis is read from.
_COUNTER_FIELD = {"partition": "kspace_encode_step_2", "phase_encode": "kspace_encode_step_1"}


def _is_set(flags: np.ndarray, bit: int) -> np.ndarray:
    return (flags & np.uint64(1 << (bit - 1))) != 0


def _space(header: Any, index: int) -> dict[str, Any]:
    """Layout of encoding space ``index``: extents, readout length, matrix and field of view.

    A Cartesian space has as many phase encodes and partitions as the larger of
    its encoded matrix and its ``kspace_encoding_step_1`` and
    ``kspace_encoding_step_2`` limits, since an undersampled grid still needs
    every line.  A non-Cartesian space's encoded matrix is the image's rather
    than the acquisition's, so its extents are the limits alone, which count
    shots and partitions, and zero where the header states none, for the
    readouts' counters to size.  The reconstructed matrix and field
    of view fall back to the encoded space when the header has no ``reconSpace``.
    """
    encodings = list(getattr(header, "encoding", None) or ())
    if not 0 <= index < len(encodings):
        raise ValueError(
            f"the header describes {len(encodings)} encoding spaces, not one numbered {index}"
        )
    encoding = encodings[index]
    encoded = encoding.encodedSpace
    recon = getattr(encoding, "reconSpace", None) or encoded
    limits = getattr(encoding, "encodingLimits", None)

    extents = [(name, _limit(limits, name)) for name in LOOP_COUNTERS]
    extents = [(name, extent) for name, extent in extents if extent > 1]
    views = _limit(limits, "kspace_encoding_step_1")
    partitions = _limit(limits, "kspace_encoding_step_2")
    trajectory = getattr(encoding, "trajectory", None)
    name = getattr(trajectory, "name", None) or str(trajectory or "cartesian")
    cartesian = name.rsplit(".", 1)[-1].upper() == "CARTESIAN"
    if cartesian:
        views = max(views, int(encoded.matrixSize.y), 1)
        partitions = max(partitions, int(encoded.matrixSize.z))
    extents += [("partition", partitions), ("phase_encode", views)]

    matrix = tuple(int(getattr(recon.matrixSize, axis)) for axis in "xyz")
    fov = getattr(recon, "fieldOfView_mm", None)
    fov_mm = None if fov is None else tuple(float(getattr(fov, axis) or 0.0) for axis in "xyz")
    return {
        "extents": tuple(extents),
        "readout": int(encoded.matrixSize.x),
        "matrix": matrix,
        "fov_mm": fov_mm,
        "fov_m": None if fov_mm is None or not all(fov_mm) else tuple(1e-3 * v for v in fov_mm),
    }


def _limit(limits: Any, name: str) -> int:
    """Extent of one encoding limit, or 0 when the header does not state it."""
    entry = getattr(limits, name, None) if limits is not None else None
    maximum = getattr(entry, "maximum", None) if entry is not None else None
    return 0 if maximum is None else int(maximum) + 1


def _readouts(head: np.ndarray) -> dict[str, torch.Tensor]:
    idx = head["idx"]
    table = {name: idx[name] for name in idx.dtype.names if name != "user"}
    for name in (
        "flags",
        "scan_counter",
        "acquisition_time_stamp",
        "physiology_time_stamp",
        "sample_time_us",
        "center_sample",
        "position",
        "read_dir",
        "phase_dir",
        "slice_dir",
        "patient_table_position",
    ):
        table[name] = head[name]
    out = {}
    for name, values in table.items():
        values = np.asarray(values)
        if values.dtype.kind == "u":
            values = values.astype(np.int64)
        elif values.dtype.kind == "f":
            values = values.astype(np.float64)
        out[name] = torch.from_numpy(np.ascontiguousarray(values))
    return out
