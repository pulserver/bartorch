"""Cartesian and Wave-CAIPI encoding operators, and off-resonance correction.

Each is lowered into one :class:`~bartorch.linop._form.Form` and built by the
library's single encoding entry point, so a solver drives one BART operator and
each application is one call.  :func:`CartesianSense` and :func:`WaveSense` run
:class:`~bartorch.linop.NoncartesianSense`'s coil-slab loop over a Cartesian or
a wave transform; :func:`FieldCorrected` passes the planner a contraction over
time segments.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from bartorch import _layout
from bartorch._lib import DIMS, library
from bartorch._operator import Built, Shape, as_operand, dims
from bartorch.linop._base import LinearOperator, _WithNormal
from bartorch.linop._basic import Diagonal, MultiplySum, Sampling
from bartorch.linop._form import Array, Contraction, Factor, Form
from bartorch.linop._sense import NoncartesianSense

__all__ = ["CartesianSense", "FieldCorrected", "WaveSense"]


def _spatial(image_shape: Shape) -> tuple[int, tuple[int, ...]]:
    """``(coils, spatial)`` with BART's third spatial axis written out."""
    image_shape = tuple(image_shape)
    if len(image_shape) < 3:
        raise ValueError("image_shape is (coils, *spatial), for instance (coils, y, x)")
    coils, spatial = image_shape[0], image_shape[1:]
    return coils, ((1, *spatial) if 2 == len(spatial) else spatial)


class _GridSense(NoncartesianSense):
    """:class:`~bartorch.linop.NoncartesianSense` over BART's own FFT.

    The same operator, coil-slab loop and sensitivity handling, with each
    slab's transform the centred unitary FFT rather than a NUFFT.  Private:
    callers reach it through :func:`CartesianSense`.
    """

    _needs_traj = False


def _flat_along(t: torch.Tensor, axes) -> torch.Tensor | None:
    """``t`` at the first index of each of ``axes`` it is the same all along, or ``None``."""
    for axis in axes:
        if t.shape[axis] > 1:
            first = t.narrow(axis, 0, 1)
            if not torch.equal(t, first.expand_as(t)):
                return None
            t = first
    return t


def _in_bart_order(weights: torch.Tensor, placed) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``weights`` of ``(terms, *axes)`` with the axes laid out slowest BART dimension first.

    BART reads an array in the order of its dimensions, which the torch layout
    does not keep where the sets lie in front of the encoding axes.
    """
    order = sorted(range(len(placed)), key=lambda j: -placed[j])
    if order == list(range(len(placed))):
        return weights, tuple(placed)
    permuted = weights.permute(0, *(1 + j for j in order)).contiguous()
    return permuted, tuple(placed[j] for j in order)


def _segment_layout(encoding, b, c, sample_dims, image_dims):
    """The segments as the form's contraction, or ``None``.

    The sample weights may vary along one coil's samples and the image's
    along the sets, the coefficients and the voxels; weights the same along
    the batches and the coils are taken once, and weights varying along them
    are left to the sum of the segments.  An image weight that differs between
    sets is applied before the sensitivities contract them.
    """
    count = int(b.shape[0])
    oshape, ishape = tuple(encoding.oshape), tuple(encoding.ishape)
    tail = tuple(encoding._kspace_tail())
    lead = len(oshape) - len(tail)
    image_lead = len(ishape) - len(image_dims)

    samples = _flat_along(_per_segment(b, oshape, "sample weights"), range(1, 1 + lead))
    image = _flat_along(_per_segment(c, ishape, "spatial weights"), range(1, 1 + image_lead))
    if samples is None or image is None:
        return None

    samples = samples.reshape(count, *samples.shape[1 + lead :])
    image = image.reshape(count, *image.shape[1 + image_lead :])
    samples, sample_dims = _in_bart_order(samples, sample_dims)
    image, image_dims = _in_bart_order(image, image_dims)
    samples = as_operand(samples, tuple(samples.shape), "sample weights")
    image = as_operand(image, tuple(image.shape), "spatial weights")
    sample_vector = _layout.vector({d: int(n) for d, n in zip(sample_dims, samples.shape[1:])})
    image_vector = _layout.vector({d: int(n) for d, n in zip(image_dims, image.shape[1:])})
    return Contraction(count, Array(samples, sample_vector), Array(image, image_vector))


class _Segmentable:
    """A grid encoding whose coil loop a contraction over terms can go inside.

    The axes each side's weights are laid out on: the image's sets,
    coefficients and voxels, and one coil's samples, which carry the frames as
    well where a basis contracts them.
    """

    def _spatial_dims(self):
        return (2, 1, 0) if self.ndim == 3 else (1, 0)

    def _image_dims(self):
        _, image = self._encoding_placement()
        sets = (_layout.MAPS,) if self.has_sets else ()
        return (*sets, *image, *self._spatial_dims())

    def _sample_dims(self):
        return ((5,) if self._grid_basis is not None else ()) + self._spatial_dims()


class _CartesianNative(_Segmentable, _GridSense):
    """:class:`_GridSense` with the pattern and the basis inside the coil loop.

    Each slab's transform applies the pattern and the basis, so the k-space is
    not revisited for them.  The normal transforms only the axes the pattern
    varies along and applies the collapsed kernel between them; without
    ``toeplitz`` it is the forward and adjoint applications.  With a basis the
    image carries coefficients in front of the spatial axes and the samples
    carry frames in front of theirs.
    """

    def __init__(self, sensitivities, image_shape, pattern, basis, toeplitz=True, **kwargs):
        self._grid_pattern = (
            None if pattern is None else as_operand(pattern, tuple(pattern.shape), "pattern")
        )
        self._grid_basis = None
        if basis is not None:
            matrix, coeffs, frames = _basis_matrix(basis)
            self._grid_basis = matrix.contiguous()
        self._grid_toeplitz = bool(toeplitz)
        super().__init__(sensitivities, image_shape, **kwargs)
        if self._grid_pattern is not None:
            tail = self._kspace_tail()
            got = (1,) * (len(tail) - self._grid_pattern.ndim) + tuple(self._grid_pattern.shape)
            if len(got) != len(tail) or any(g not in (1, f) for g, f in zip(got, tail)):
                raise ValueError(
                    f"a pattern of {tuple(self._grid_pattern.shape)} does not broadcast over one "
                    f"coil's samples {tail}"
                )
            self._grid_pattern = self._grid_pattern.reshape(got)

    def _grid_encoding(self):
        return () if self._grid_basis is None else (int(self._grid_basis.shape[1]),)

    def _image_encoding(self):
        return () if self._grid_basis is None else (int(self._grid_basis.shape[0]),)

    def _has_basis(self):
        return self._grid_basis is not None

    def _form(self) -> Form:
        from bartorch._layout import vector

        p, b = self._grid_pattern, self._grid_basis
        pvec = bvec = None
        if p is not None:
            shape = tuple(p.shape)
            spatial = (1,) * (3 - min(len(shape), self.ndim)) + shape[
                max(len(shape) - self.ndim, 0) :
            ]
            z, y, x = spatial[-3:]
            placed = {0: x, 1: y, 2: z}
            if b is not None:
                placed[5] = shape[0]
            pvec = vector(placed)
        if b is not None:
            bvec = vector({5: b.shape[1], 6: b.shape[0]})
        return Form(
            transform="fft",
            max_vector=self._max_vector(),
            kspace_vector=self._kspace_vector(),
            sensitivities=Array(self.sensitivities, self._sens_vector()),
            kernels=self.kernels,
            pattern=None if p is None else Array(p, pvec),
            basis=None if b is None else Array(b, bvec),
            toeplitz=self._grid_toeplitz,
            coil_batch=self.coil_batch,
            fold_maps=self.fold_maps,
            coils=self.coils,
            sets=self.sets,
            batch_dim=self._batch_dim(),
            coeffs=1 if b is None else int(b.shape[0]),
        )

    def _create(self) -> Built:
        from bartorch.linop._sense import build_form

        return build_form(self, self._form())


def _checked_positions(positions, frames, encodes, readout=None) -> torch.Tensor:
    """Positions as int64 on the host, checked against the frames a basis has and the phase encodes.

    With ``readout``, the readout's length, a position may also carry one
    index more, along it: a single sample on the grid.  Checked before the
    operator is built, which happens as it is made.
    """
    pos = torch.as_tensor(positions)
    if pos.is_floating_point() or pos.is_complex():
        raise ValueError("positions are integer phase-encode indices")
    pos = pos.to(device="cpu", dtype=torch.int64).contiguous()
    if pos.ndim < 2:
        raise ValueError(f"positions are (*encoding, shots, d), not {tuple(pos.shape)}")
    lead = tuple(pos.shape[:-2])
    if frames is None and lead:
        raise ValueError(f"positions over frames {lead} need a basis to contract them")
    if frames is not None and lead != (frames,):
        raise ValueError(f"positions over frames {lead}, and a basis of {frames}")
    if readout is not None and pos.shape[-1] == len(encodes) + 1:
        encodes = (*encodes, readout)
    if pos.shape[-1] != len(encodes):
        raise ValueError(
            f"positions of {pos.shape[-1]} indices, "
            f"for {len(encodes)} phase-encode axes {tuple(encodes)}"
        )
    padding = (pos == -1).all(-1)
    inside = ((pos >= 0) & (pos < torch.tensor(encodes))).all(-1)
    if not bool((padding | inside).all()):
        raise ValueError(
            f"a position lies outside the phase encodes {tuple(encodes)}, and is not padding"
        )
    return pos


class _CartesianSampled(_GridSense):
    """:class:`_GridSense` over a table of the phase encodes that were sampled.

    Each frame's phase encodes are positions ``(shots, d)`` -- ``(y,)`` in 2D,
    ``(z, y)`` in 3D, ``-1`` for padding -- with the whole readout along each,
    so the samples are ``(*batches, coils, [frames,] shots, readout)`` and
    nothing the size of the phase-encode plane is held for them.  The
    transforms, the basis and the normal are :class:`_CartesianNative`'s, over
    the pattern the positions stand for.

    With one index more -- ``(y, x)``, ``(z, y, x)`` -- each position is a
    single sample on the grid, as gridded non-Cartesian samples are, and the
    samples are ``(*batches, coils, [frames,] shots)``.  The normal's kernel
    is then summed from the samples and kept only where they fall, and the
    normal transforms every spatial axis: one grid, not the doubled one a
    NUFFT's Toeplitz normal needs.
    """

    def __init__(
        self,
        sensitivities,
        image_shape,
        positions,
        basis,
        readout="kspace",
        toeplitz=True,
        weights=None,
        **kwargs,
    ):
        from bartorch.linop._sense import _grid_ndim

        if readout not in ("kspace", "image"):
            raise ValueError(f"the readout is 'kspace' or 'image', not {readout!r}")
        self._grid_basis = None
        frames = None
        if basis is not None:
            matrix, _, frames = _basis_matrix(basis)
            self._grid_basis = matrix.contiguous()
        ndim = _grid_ndim(
            sensitivities, image_shape, kwargs.get("kernels", False), kwargs.get("ndim")
        )
        encodes = tuple(image_shape)[len(image_shape) - ndim : -1]
        self._positions = _checked_positions(positions, frames, encodes, int(image_shape[-1]))
        self._points = self._positions.shape[-1] == len(encodes) + 1
        if self._points and readout != "kspace":
            raise ValueError("samples on the grid are in k-space along every axis")
        self._position_weights = None
        if weights is not None:
            w = torch.as_tensor(weights)
            if tuple(w.shape) != tuple(self._positions.shape[:-1]):
                raise ValueError(
                    f"weights of {tuple(w.shape)}, for positions of {tuple(self._positions.shape)}"
                )
            self._position_weights = w.to(device="cpu", dtype=torch.complex64).contiguous()
        self._kspace_readout = readout == "kspace"
        self._grid_toeplitz = bool(toeplitz)
        super().__init__(sensitivities, image_shape, **kwargs)

    def _grid_encoding(self):
        return tuple(int(n) for n in self._positions.shape[:-2])

    def _image_encoding(self):
        return () if self._grid_basis is None else (int(self._grid_basis.shape[0]),)

    def _has_basis(self):
        return self._grid_basis is not None

    def _kspace_tail(self):
        readout = () if self._points else (int(self.spatial[-1]),)
        return (*self.encoding, int(self._positions.shape[-2]), *readout)

    def _kspace_vector(self):
        readout = 1 if self._points else self.spatial[-1]
        base = {1: readout, 2: int(self._positions.shape[-2]), _layout.COIL: self.coils}
        return self._encoding_vector(base, self.encoding)

    def _form(self) -> Form:
        b, pos = self._grid_basis, self._positions
        bvec = None if b is None else _layout.vector({5: b.shape[1], 6: b.shape[0]})
        return Form(
            transform="fft",
            max_vector=self._max_vector(),
            kspace_vector=self._kspace_vector(),
            sensitivities=Array(self.sensitivities, self._sens_vector()),
            kernels=self.kernels,
            basis=None if b is None else Array(b, bvec),
            positions=pos,
            position_weights=self._position_weights,
            frames=1 if b is None else int(b.shape[1]),
            shots=int(pos.shape[-2]),
            components=int(pos.shape[-1]),
            kspace_readout=self._kspace_readout,
            toeplitz=self._grid_toeplitz,
            coil_batch=self.coil_batch,
            fold_maps=self.fold_maps,
            coils=self.coils,
            sets=self.sets,
            batch_dim=self._batch_dim(),
            coeffs=1 if b is None else int(b.shape[0]),
        )

    def _create(self) -> Built:
        from bartorch.linop._sense import build_form

        return build_form(self, self._form())


class _WaveNative(_Segmentable, _GridSense):
    """:class:`_GridSense` over the wave encoding, with everything after the coils in the coil loop.

    Each slab's transform zero-fills the readout to ``readout`` about its
    centre, transforms along it, multiplies by the point spread function and
    transforms along the phase encodes -- ``src/wave.c``'s chain -- with the
    pattern or the positions, and a basis, after it as :func:`CartesianSense`
    has them.
    """

    def __init__(
        self,
        sensitivities,
        psf,
        image_shape,
        readout,
        pattern,
        positions,
        basis,
        centred,
        toeplitz,
        **kwargs,
    ):
        from bartorch.linop._sense import _grid_ndim

        image_shape = tuple(image_shape)
        self._wave_readout = int(readout)
        if self._wave_readout < image_shape[-1]:
            raise ValueError(
                f"an oversampled readout of {readout} is shorter than the image's {image_shape[-1]}"
            )
        if pattern is not None and positions is not None:
            raise ValueError("give a pattern or positions, not both")
        self._wave_centred = bool(centred)
        self._grid_toeplitz = bool(toeplitz)

        self._grid_basis = None
        frames = None
        if basis is not None:
            matrix, _, frames = _basis_matrix(basis)
            self._grid_basis = matrix.contiguous()

        ndim = _grid_ndim(
            sensitivities, image_shape, kwargs.get("kernels", False), kwargs.get("ndim")
        )
        spatial = image_shape[len(image_shape) - ndim :]
        over = (*spatial[:-1], self._wave_readout)

        # The point spread function is over one coil's samples before any frame.
        w = as_operand(psf, tuple(psf.shape), "psf")
        self._psf = (
            _broadcastable(_one_coil(w, len(over), "psf"), over, "psf").expand(over).contiguous()
        )

        self._positions = None
        if positions is not None:
            self._positions = _checked_positions(positions, frames, spatial[:-1])

        self._grid_pattern = None
        if pattern is not None:
            tail = (*(() if frames is None else (frames,)), *over)
            m = as_operand(pattern, tuple(pattern.shape), "pattern")
            self._grid_pattern = _broadcastable(_one_coil(m, len(tail), "pattern"), tail, "pattern")

        super().__init__(sensitivities, image_shape, **kwargs)

    def _sample_dims(self):
        if self._positions is None:
            return super()._sample_dims()
        return ((5,) if self._grid_basis is not None else ()) + (2, 1)

    def _grid_encoding(self):
        return () if self._grid_basis is None else (int(self._grid_basis.shape[1]),)

    def _image_encoding(self):
        return () if self._grid_basis is None else (int(self._grid_basis.shape[0]),)

    def _has_basis(self):
        return self._grid_basis is not None

    def _kspace_tail(self):
        if self._positions is not None:
            return (*self.encoding, int(self._positions.shape[-2]), self._wave_readout)
        return (*self.encoding, *self.spatial[:-1], self._wave_readout)

    def _kspace_vector(self):
        if self._positions is not None:
            base = {
                1: self._wave_readout,
                2: int(self._positions.shape[-2]),
                _layout.COIL: self.coils,
            }
        else:
            z, y, _ = self._spatial3()
            base = {0: self._wave_readout, 1: y, 2: z, _layout.COIL: self.coils}
        return self._encoding_vector(base, self.encoding)

    def _form(self) -> Form:
        w, p, b, pos = self._psf, self._grid_pattern, self._grid_basis, self._positions
        pvec = bvec = None
        if p is not None:
            shape = tuple(p.shape)
            spatial = (1,) * (3 - min(len(shape), self.ndim)) + shape[
                max(len(shape) - self.ndim, 0) :
            ]
            z, y, x = spatial[-3:]
            placed = {0: x, 1: y, 2: z}
            if b is not None:
                placed[5] = shape[0]
            pvec = _layout.vector(placed)
        if b is not None:
            bvec = _layout.vector({5: b.shape[1], 6: b.shape[0]})
        return Form(
            transform="wave",
            max_vector=self._max_vector(),
            kspace_vector=self._kspace_vector(),
            sensitivities=Array(self.sensitivities, self._sens_vector()),
            kernels=self.kernels,
            pattern=None if p is None else Array(p, pvec),
            basis=None if b is None else Array(b, bvec),
            positions=pos,
            frames=1 if b is None else int(b.shape[1]),
            shots=0 if pos is None else int(pos.shape[-2]),
            components=0 if pos is None else int(pos.shape[-1]),
            readout=self._wave_readout,
            psf=w,
            centred=self._wave_centred,
            toeplitz=self._grid_toeplitz,
            coil_batch=self.coil_batch,
            fold_maps=self.fold_maps,
            coils=self.coils,
            sets=self.sets,
            batch_dim=self._batch_dim(),
            coeffs=1 if b is None else int(b.shape[0]),
        )

    def _create(self) -> Built:
        from bartorch.linop._sense import build_form

        return build_form(self, self._form())


class _Relabel(LinearOperator):
    """``op`` over other shapes holding the same elements in the same order.

    BART's ``operator_reshape``: the dimensions are relabelled, nothing is
    copied, and the operator keeps its own normal.
    """

    def __init__(self, op: LinearOperator, oshape: Shape, ishape: Shape):
        self.op = op._bart()
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        super().__init__()

    def _create(self) -> Built:
        device = self.op.device
        ptr = self._under_lock(
            library().bartorch_linop_reshaped,
            self.op._h.ptr,
            DIMS,
            dims(self.oshape),
            dims(self.ishape),
            device=device,
        )
        return Built(ptr, self.ishape, self.oshape, keep=(self.op,), device=device)


class _SegmentedSense(NoncartesianSense):
    """:class:`~bartorch.linop.NoncartesianSense` read through a basis over the samples.

    The image carries ``L`` segment images in front of its spatial axes, and a
    sample is ``sum_l b_l(t) E(x_l)`` -- time segmentation, with each
    segment's sample weights as a basis along the shots and the readout.  The
    normal is the Toeplitz one over that basis's packed Gram, so the segments
    cost a kernel per pair of them rather than a transform each.
    """

    # The basis lies along the shots and the samples, which a decoupled stack
    # ravels together.
    _decouples = False

    def __init__(self, encoding: NoncartesianSense, basis: torch.Tensor):
        self._sample_basis = basis
        segments = int(basis.shape[0])
        super().__init__(
            encoding.sensitivities,
            (*encoding.batches, segments, *encoding.spatial),
            traj=encoding.traj,
            kernels=encoding.kernels,
            toeplitz=encoding.toeplitz,
            weights=encoding.weights,
            device=encoding.device,
            coil_batch=encoding.coil_batch,
            fold_maps=encoding.fold_maps,
        )

    def _image_encoding(self):
        return (int(self._sample_basis.shape[0]),)

    def _max_vector(self):
        z, y, x = self._spatial3()
        return _layout.vector(
            {
                _layout.READ: x,
                _layout.PHS1: y,
                _layout.PHS2: z,
                _layout.COIL: self.coils,
                _layout.MAPS: self.sets,
                _layout.COEFF: int(self._sample_basis.shape[0]),
            }
        )

    def _basis_layout(self):
        b = self._sample_basis
        return b, _layout.vector({1: b.shape[2], 2: b.shape[1], _layout.COEFF: b.shape[0]})


def _per_segment(values: torch.Tensor, shape: tuple[int, ...], what: str) -> torch.Tensor:
    """``values`` of ``(segments, ...)``, what follows the segments broadcast over ``shape``."""
    one = _broadcastable(values[0], shape, what)
    return values.reshape(values.shape[0], *one.shape)


def contracted(encoding, b: torch.Tensor, c: torch.Tensor) -> LinearOperator | None:
    """``sum_l diag(b_l) E diag(c_l)`` as one encoding, or ``None``.

    What the planner reaches for a sum of chains sharing an encoding.  On a
    grid the contraction goes inside the coil loop, around the transform each
    slab carries, and the normal is the two applications: the closed form
    would save no transform there.  Over a NUFFT it becomes a subspace basis
    along the samples, whose Toeplitz normal is a point spread function per
    pair of terms rather than two transforms per term per coil.

    Off the grid, with several sets of maps or a trajectory per item, the terms
    go inside the coil loop as they do on it, where the subspace form does not
    take them.

    ``None`` says the factors do not fit the form -- weights that vary along
    the batches or the coils, or an encoding that already carries a
    contraction -- and the sum of chains stands instead.
    """
    if isinstance(encoding, _Segmentable):
        return _grid_contraction(encoding, b, c)
    out = _nufft_contraction(encoding, b, c)
    if (
        out is None
        and type(encoding) is NoncartesianSense
        and (encoding.sets > 1 or encoding._item_vector() is not None)
    ):
        out = _grid_contraction(encoding, b, c, slices=False)
    return out


def _picks_each_set(c: torch.Tensor, sets: int, axis: int) -> bool:
    """Whether term ``l`` of ``c`` is the indicator of set ``l`` and nothing else."""
    if int(c.shape[0]) != sets or int(c.shape[1 + axis]) != sets:
        return False
    for term in range(sets):
        for other in range(sets):
            want = 1.0 if term == other else 0.0
            if not bool(torch.all(c[term].select(axis, other) == want)):
                return False
    return True


def _slice_layout(encoding, b: torch.Tensor, c: torch.Tensor):
    """The terms as a phase per set summed over on the far side, or ``None``.

    What a simultaneous-multislice group is: the image carries the slices, the
    sensitivities vary along them, and each slice's samples take their own
    phase before the slices add up.  The terms say so by picking one slice
    each on the image side, which is the only image factor the sets can carry
    -- anything else would have to be applied before the sensitivities, where
    the contraction does not reach.
    """
    if not encoding.has_sets or encoding.sets < 2:
        return None
    nb = len(encoding.batches)
    image = _per_segment(c, tuple(encoding.ishape), "spatial weights")
    if not _picks_each_set(image, encoding.sets, nb):
        return None

    oshape = tuple(encoding.oshape)
    tail = tuple(encoding._kspace_tail())
    lead = len(oshape) - len(tail)
    samples = _flat_along(_per_segment(b, oshape, "sample weights"), range(1, 1 + lead))
    if samples is None:
        return None
    samples = samples.reshape(encoding.sets, *samples.shape[1 + lead :])
    samples = as_operand(samples, tuple(samples.shape), "slice phase")

    placed = {_layout.MAPS: encoding.sets}
    placed.update(dict(zip(encoding._sample_dims(), samples.shape[1:])))
    return Array(samples, _layout.vector(placed))


def _grid_contraction(
    encoding, b: torch.Tensor, c: torch.Tensor, slices: bool = True
) -> LinearOperator | None:
    """The contraction in the coil loop of an encoding, or ``None``.

    ``slices`` allows the phase-per-set form, which only a grid transform takes.
    """
    from bartorch.linop._sense import _Encoded

    form = encoding._form()
    if form.contraction is not None or form.slice_phase is not None:
        return None

    phase = _slice_layout(encoding, b, c) if slices else None
    if phase is not None:
        return _Encoded(encoding, replace(form, slice_phase=phase))

    layout = _segment_layout(encoding, b, c, encoding._sample_dims(), encoding._image_dims())
    if layout is None:
        return None
    return _Encoded(encoding, form.with_contraction(layout))


def _nufft_contraction(encoding, b: torch.Tensor, c: torch.Tensor) -> LinearOperator | None:
    """The contraction over a NUFFT as one subspace operator, or ``None``.

    The spatial weights fan the image out into one image per term, and the
    terms' sample weights are a basis over the samples.  Taken where the
    encoding is a plain non-Cartesian SENSE operator with no basis, sets or
    encoding axes of its own, and where the sample weights vary along the
    shots and the readout alone.

    A basis along the samples is a transform only the substitution computes:
    BART's own gridder asserts that the basis is trivial over the sample axes
    (``nufft_set_traj`` in ``noncart/nufft.c``).  So where the gridder is the
    answers -- ``_finufft.barts_own_gridder()`` and ``use_in_tools(False)``,
    which are the agreement check and the tests -- there is no such operator,
    and the planner falls back to the sum of chains.
    """
    from bartorch import _finufft

    if type(encoding) is not NoncartesianSense:
        return None
    if encoding.basis is not None or encoding.sets > 1 or encoding.encoding:
        return None
    if not _finufft.serves(encoding.device.type == "cuda"):
        return None

    segments = int(b.shape[0])
    oshape, ishape = tuple(encoding.oshape), tuple(encoding.ishape)
    weights = _per_segment(b, oshape, "sample weights")
    if any(n != 1 for n in weights.shape[1:-2]):
        return None
    basis = weights.reshape(segments, weights.shape[-2], weights.shape[-1]).contiguous()

    nb = len(encoding.batches)
    spatial = _per_segment(c, ishape, "spatial weights")
    fan = spatial.movedim(0, nb).contiguous()
    lifted = (*ishape[:nb], 1, *ishape[nb:])
    fanned = (*ishape[:nb], segments, *ishape[nb:])
    C = _Relabel(MultiplySum(fan, lifted, fanned), fanned, ishape)

    E = _SegmentedSense(encoding, basis)
    out = _WithNormal(E @ C, C.H @ E.gram() @ C)

    # The fan is an image-side factor of the composition rather than of the
    # encoding, so the plan reports it beside the sensitivities.
    out._plan = replace(
        E.plan,
        image=(*E.plan.image, Factor("segment weights", tuple(fan.shape), ("terms", "voxels"))),
    )
    return out


#: The gyromagnetic ratio of hydrogen, in Hz per Gauss, as BART's ``wavepsf`` has it.
_LARMOR = 4257.56


def _fftc1(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """The centred unitary transform of a vector of even length."""
    fn = torch.fft.ifft if inverse else torch.fft.fft
    return torch.fft.fftshift(fn(torch.fft.ifftshift(x), norm="ortho"))


def _wave_phase_per_cm(
    readout, cycles, max_grad, max_slew, adc, cosine, delay=0.0, scale=1.0
) -> torch.Tensor:
    """Phase per cm along an oversampled readout of a sine or cosine gradient wave.

    BART's ``wavepsf``: the wave on a 10 µs raster over ``adc`` milliseconds,
    as strong as the amplitude and the slew allow, its phase integrated with
    the trapezoid rule from the pre-phase that centres the sine, and resampled
    to ``readout`` points by zero-filling its centred spectrum.

    ``scale`` multiplies the phase and ``delay``, in milliseconds, moves it
    later in time: a linear phase on its spectrum, so a delay need not fall on
    the raster.  The wave is a whole number of cycles over the readout, so its
    phase is periodic there.  At their defaults the function is BART's.
    """
    dt = 1e-5
    points = int(round(adc * 1e-3 / dt))
    w = 2 * math.pi * cycles / (points * dt)
    amp = max_grad if max_slew >= w * max_grad else max_slew / w

    t = torch.arange(points, dtype=torch.float64) * dt
    g = amp * (torch.cos(w * t) if cosine else torch.sin(w * t))
    before = torch.cumsum(g, 0) - g
    phase = 2 * math.pi * _LARMOR * ((before + g / 2) * dt - amp / w)

    spectrum = _fftc1(phase.to(torch.complex128))
    if delay:
        frequency = (torch.arange(points, dtype=torch.float64) - points // 2) / (points * dt)
        spectrum = spectrum * torch.exp(-2j * math.pi * frequency * (delay * 1e-3))
    start = abs(readout // 2 - points // 2)
    if readout >= points:
        resized = torch.zeros(readout, dtype=torch.complex128)
        resized[start : start + points] = spectrum
    else:
        resized = spectrum[start : start + readout]
    return scale * _fftc1(resized, inverse=True).real * math.sqrt(readout / points)


def _per_axis(value, n: int, what: str) -> tuple[float, ...]:
    """One value for each of ``n`` phase-encode axes, ``(z, y)`` or ``(y,)``."""
    values = (
        tuple(float(v) for v in value) if isinstance(value, (tuple, list)) else (float(value),) * n
    )
    if len(values) != n:
        raise ValueError(f"{what} has {len(values)} values for {n} phase-encode axes")
    return values


def _wave_psf(
    readout, encodes, max_grad, max_slew, cycles, adc, resolution, offset, delay=0.0, scale=1.0
) -> torch.Tensor:
    """The wave point-spread function over ``(*encodes, readout)``.

    A sine wave drives y and, in 3D, a cosine wave drives z; each axis
    contributes ``exp(-i phase_per_cm * location)``, with a location in cm
    measured from the middle voxel and shifted by ``offset``.  ``delay`` and
    ``scale`` are each axis's gradient delay and amplitude error, as
    :func:`_wave_phase_per_cm` applies them.
    """
    encodes = tuple(int(n) for n in encodes)
    resolutions = _per_axis(resolution, len(encodes), "resolution")
    offsets = _per_axis(offset, len(encodes), "offset")
    delays = _per_axis(delay, len(encodes), "delay")
    scales = _per_axis(scale, len(encodes), "scale")

    out = torch.ones((*encodes, readout), dtype=torch.complex128)
    for axis, (n, step, shift) in enumerate(zip(encodes, resolutions, offsets)):
        cosine = len(encodes) == 2 and axis == 0
        ppcm = _wave_phase_per_cm(
            readout, cycles, max_grad, max_slew, adc, cosine, delays[axis], scales[axis]
        )
        location = step * (torch.arange(n, dtype=torch.float64) - n // 2) - shift
        shape = [1] * len(encodes) + [readout]
        shape[axis] = n
        out = out * torch.exp(-1j * location[:, None] * ppcm[None, :]).reshape(shape)
    return out


def _one_coil(values: torch.Tensor, rank: int, what: str) -> torch.Tensor:
    """``values`` without the leading axes of one that one coil's samples do not have."""
    while values.ndim > rank and values.shape[0] == 1:
        values = values.reshape(values.shape[1:])
    if values.ndim > rank:
        raise ValueError(
            f"{what} of {tuple(values.shape)} varies along an axis in front of one coil's "
            f"{rank} sample axes"
        )
    return values


def _broadcastable(values: torch.Tensor, shape: tuple[int, ...], what: str) -> torch.Tensor:
    """``values`` given the rank of ``shape``, with ones where it is to broadcast."""
    got = tuple(values.shape)
    if len(got) > len(shape):
        raise ValueError(f"{what} has {len(got)} axes, more than the operator's {len(shape)}")
    widened = (1,) * (len(shape) - len(got)) + got
    for axis, (n, full) in enumerate(zip(widened, shape)):
        if n not in (1, full):
            raise ValueError(f"{what} is {n} along axis {axis}, where the operator is {full}")
    return values.reshape(widened)


def _basis_matrix(basis: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """``(coeffs, frames)`` read off a basis whose remaining axes are one."""
    b = as_operand(basis, tuple(basis.shape), "basis")
    if b.ndim < 2:
        raise ValueError(f"a basis is (coeffs, frames, 1, ...), not {tuple(b.shape)}")
    if any(n != 1 for n in b.shape[2:]):
        raise ValueError(f"a basis is (coeffs, frames, 1, ...), not {tuple(b.shape)}")
    coeffs, frames = int(b.shape[0]), int(b.shape[1])
    return b.reshape(coeffs, frames), coeffs, frames


def CartesianSense(  # noqa: N802  (it is a constructor)
    sensitivities: torch.Tensor,
    image_shape: Shape,
    pattern: torch.Tensor | None = None,
    *,
    positions: torch.Tensor | None = None,
    readout: str = "kspace",
    basis: torch.Tensor | None = None,
    toeplitz: bool = True,
    **kwargs,
) -> LinearOperator:
    r"""Cartesian SENSE encoding operator.

    .. math::

        A = P F S

    with :math:`S` the coil sensitivities, :math:`F` the centred unitary FFT
    over the spatial axes and :math:`P` the sampling pattern.  With a temporal
    basis :math:`\Phi` ``(coeffs, frames)`` the image holds subspace
    coefficients (T2 shuffling):

    .. math::

        y[c, t] = P[t] \odot \sum_a \Phi[a, t] \, F(S[c] \odot x[a])

    Sampling and subspace expansion are performed within the coil-slab loop of
    :class:`~bartorch.linop.NoncartesianSense`, whose remaining keyword
    arguments are also accepted. For even spatial dimensions the sampling
    pattern or basis can be combined with uncentred FFTs and image- and
    sample-domain centring factors (``plan.centring == "folded"``), without
    changing the centred operator.

    Parameters
    ----------
    sensitivities : tensor
        Coil sensitivities ``([batch, sets,] coils, [z,] y, x)``, or k-space
        kernels with ``kernels=True``.
    image_shape : tuple of int
        ``(*batches, [batch,] [sets,] [coeffs,] [z,] y, x)``.  The samples
        are ``(*batches, [batch,] coils, [frames,] [z,] y, x)``.
    pattern : tensor, default=None
        Binary sampling mask broadcast over one coil's samples
        ``([frames,] [z,] y, x)``; ``(y, 1)`` samples whole readouts.
    positions : tensor, default=None
        Alternative to ``pattern``: integer indices ``([frames,] shots, d)`` of
        the acquired phase encodes, ``-1`` for padding.
    weights : tensor, default=None
        With ``positions``, a weight per position ``([frames,] shots)``, such
        as the square root of a density compensation: it multiplies the
        samples, conjugated on the adjoint, and enters the normal squared.
    readout : {"kspace", "image"}, default='kspace'
        With ``positions``, whether the samples are in k-space along the
        readout or already inverse-transformed along it (hybrid space).
    basis : tensor, default=None
        Temporal subspace basis ``(coeffs, frames)``.
    toeplitz : bool, default=True
        With a pattern, positions or a basis, apply the normal in closed form
        (see Notes) rather than as the forward and adjoint applications.
    kernels : bool, default=False
        Read ``sensitivities`` as k-space kernels.
    coil_batch : int, default=1
        Coils per processing batch; zero processes all coils together.
    modulated : bool, default=False
        Use BART's uncentred sample convention (an ``fftmod`` on the sample
        axes) instead of the centred one :func:`bartorch.fft` produces.
    device : torch.device or str, default=None
        Device for construction and computation; defaults to the device of the
        sensitivities.
    ndim : int, default=None
        Number of spatial axes (2 or 3) where the sensitivities and the image
        do not determine it.
    kspace_shape : tuple of int, default=None
        Sample shape, which must be the default above.
    fold_maps : bool, default=True
        Apply the sensitivities inside the normal's transform where possible.

    Returns
    -------
    LinearOperator

    Raises
    ------
    ValueError
        When ``traj`` is given, when both ``pattern`` and ``positions`` are,
        or when ``readout`` is ``"image"`` without ``positions``.
    NotImplementedError
        For ``positions`` with ``modulated=True``.

    Notes
    -----
    For a single sensitivity-map set and a grid sampling mask, the normal
    operator may be expressed using the k-space kernel

    .. math::

        K_{a',a}(k) = \sum_t |P_t(k)|^2\,
            \overline{\Phi[a', t]}\,\Phi[a,t].

    The corresponding normal operator is

    .. math::

        (A^H A x)_{a'} = \sum_c \overline{S_c}\odot F^H
            \left[\sum_a K_{a',a}\odot F(S_c\odot x_a)\right].

    The sum over frames is precomputed, so each application of the normal
    operator avoids explicitly forming the frames. Transforms along axes on
    which the sampling pattern is constant cancel. The modulated sample
    convention differs only by a unit-modulus phase, leaving the normal
    unchanged.

    ``positions``: The samples are then ``(*batches, [batch,] coils, [frames,]
    shots, x)``. With ``d`` one more, indexing ``(y, x)`` or ``(z, y, x)``, each
    position is a single sample on the grid -- gridded non-Cartesian samples, say --
    and the samples are ``(*batches, [batch,] coils, [frames,] shots)``.

    Examples
    --------
    >>> import torch, bartorch
    >>> from bartorch import linop, tools
    >>> kspace = tools.phantom(32, coils=4, kspace=True)
    >>> maps = tools.ecalib(kspace, maps=1)[:, 0]               # (coils, y, x)
    >>> mask = torch.zeros(32, 1, dtype=torch.complex64)
    >>> mask[::2] = 1
    >>> A = linop.CartesianSense(maps, (32, 32), pattern=mask)
    >>> A.ishape, A.oshape
    ((32, 32), (4, 32, 32))
    >>> image = bartorch.optim.cg(kspace[:, 0] * mask, A, maxiter=10)
    >>> image.shape
    torch.Size([32, 32])
    """
    if kwargs.get("traj") is not None:
        raise ValueError("a trajectory makes this non-Cartesian; use NoncartesianSense for that")

    if positions is not None:
        if pattern is not None:
            raise ValueError("give a pattern or positions, not both")
        if kwargs.get("modulated", False):
            raise NotImplementedError("positions are laid out in the centred convention only")
        return _CartesianSampled(
            sensitivities,
            image_shape,
            positions,
            basis,
            readout=readout,
            toeplitz=toeplitz,
            **kwargs,
        )
    if readout != "kspace":
        raise ValueError("the readout convention is for positions; dense samples are k-space")

    if basis is None and pattern is None:
        return _GridSense(sensitivities, image_shape, **kwargs)

    if not kwargs.pop("modulated", False):
        return _CartesianNative(
            sensitivities, image_shape, pattern, basis, toeplitz=toeplitz, **kwargs
        )

    if basis is None:
        encoding = _GridSense(sensitivities, image_shape, modulated=True, **kwargs)
        mask = as_operand(pattern, tuple(pattern.shape), "pattern")
        return Sampling(mask, encoding.oshape) @ encoding

    from bartorch._fourier import fftmod

    native = _CartesianNative(
        sensitivities, image_shape, pattern, basis, toeplitz=toeplitz, **kwargs
    )
    axes = tuple(range(-native.ndim, 0))
    phase = fftmod(torch.ones(native.spatial, dtype=torch.complex64), axes, inverse=True)
    phase = _broadcastable(phase, native.oshape, "phase")
    return _WithNormal(Diagonal(phase, native.oshape) @ native, native.gram())


def WaveSense(  # noqa: N802  (it is a constructor)
    sensitivities: torch.Tensor,
    image_shape: Shape,
    readout: int,
    pattern: torch.Tensor | None = None,
    centred: bool = False,
    *,
    psf: torch.Tensor | None = None,
    calibration=None,
    max_grad: float | None = None,
    max_slew: float | None = None,
    cycles: int | None = None,
    adc: float | None = None,
    resolution: float | tuple[float, ...] | None = None,
    offset: float | tuple[float, ...] = 0.0,
    delay: float | tuple[float, ...] = 0.0,
    scale: float | tuple[float, ...] = 1.0,
    positions: torch.Tensor | None = None,
    basis: torch.Tensor | None = None,
    toeplitz: bool = True,
    kernels: bool = False,
    coil_batch: int = 1,
    device: torch.device | str | None = None,
    ndim: int | None = None,
) -> LinearOperator:
    """Wave-CAIPI encoding operator.

    The operator composition implemented by BART ``wave`` (``src/wave.c``) is::

        Sampling . FFT(phase encodes) . Diagonal(psf) . FFT(readout) . Resize . Coils

    The point spread function is given as ``psf``, or generated from a sine
    wave along y and, in 3D, a cosine wave along z, as BART's ``wavepsf``.
    A temporal basis implements Wave-Shuffling. Operations after sensitivity weighting are
    evaluated in coil batches.

    Parameters
    ----------
    sensitivities : tensor
        Coil sensitivities ``([batch, sets,] coils, [z,] y, x)``, or k-space
        kernels with ``kernels=True``.
    image_shape : tuple of int
        ``(*batches, [batch,] [sets,] [coeffs,] [z,] y, x)``, before readout
        oversampling.  The samples are ``(*batches, [batch,] coils, [frames,]
        [z,] y, readout)``.
    readout : int
        Oversampled readout length (BART's ``wx``), at least ``x``.
    pattern : tensor, default=None
        Binary sampling mask broadcast over one coil's samples
        ``([frames,] [z,] y, readout)``.
    centred : bool, default=False
        Centred, unitary transforms.  False matches BART's ``wave``
        (uncentred, unnormalized); ``wshfl`` centres them.
    psf : tensor, default=None
        Point spread function broadcast over ``([z,] y, readout)``, the same
        for every frame; see :class:`~bartorch.linop.WaveCalibration`.  Exclusive with
        the wave parameters below.
    calibration : WaveCalibration, default=None
        Fitted wave PSF for this geometry, exclusive with psf and nominal
        gradient parameters.
    max_grad : float, default=None
        Maximum gradient amplitude, G/cm.
    max_slew : float, default=None
        Maximum slew rate, G/cm/s. The wave amplitude is maximized subject to the gradient
        amplitude and slew-rate limits.
    cycles : int, default=None
        Sine cycles over the readout.
    adc : float, default=None
        Readout duration in ms, on a 10 µs gradient raster.
    resolution : float or tuple of float, default=None
        Voxel size along the phase encodes in cm, one value or ``(z, y)``.
    offset : float or tuple of float, default=0.0
        Distance of the field-of-view centre from isocentre along the phase
        encodes in cm, one value or ``(z, y)``.
    delay : float or tuple of float, default=0.0
        Gradient delay of each wave in ms, one value or ``(z, y)``.
    scale : float or tuple of float, default=1.0
        Gradient amplitude relative to nominal, one value or ``(z, y)``.
    positions : tensor, default=None
        Alternative to ``pattern``, as for
        :func:`~bartorch.linop.CartesianSense`: ``([frames,] shots, d)``.  The
        samples are then ``(*batches, [batch,] coils, [frames,] shots,
        readout)``.
    basis : tensor, default=None
        Temporal subspace basis ``(coeffs, frames)``.
    toeplitz : bool, default=True
        Apply the normal in closed form between the phase-encode transforms.
    kernels : bool, default=False
        Read ``sensitivities`` as k-space kernels.
    coil_batch : int, default=1
        Coils per slab; 0 applies all coils at once.
    device : torch.device or str, default=None
        Operator construction and execution device.
    ndim : int, default=None
        Number of spatial axes (2 or 3) where the sensitivities and the image
        do not determine it, as for a bank of four kernel axes.

    Returns
    -------
    LinearOperator

    Raises
    ------
    ValueError
        When neither ``psf`` nor all of ``max_grad``, ``max_slew``,
        ``cycles``, ``adc`` and ``resolution`` are given, when both are, when
        both ``pattern`` and ``positions`` are, or when ``readout < x``.

    Notes
    -----
    ``toeplitz``: A pattern varying along the readout keeps the forward and adjoint
    applications.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> maps = tools.ecalib(tools.phantom(16, coils=4, kspace=True), maps=1)[:, 0]
    >>> A = linop.WaveSense(maps, (16, 16), readout=48, max_grad=2.0, max_slew=18000.0,
    ...                     cycles=3, adc=4.0, resolution=0.15)
    >>> A.ishape, A.oshape
    ((16, 16), (4, 16, 48))
    """
    from bartorch.linop._sense import _grid_ndim

    wave = {
        "max_grad": max_grad,
        "max_slew": max_slew,
        "cycles": cycles,
        "adc": adc,
        "resolution": resolution,
    }
    if calibration is not None:
        if psf is not None:
            raise ValueError("give either psf or calibration")
        psf = calibration._bind(image_shape, readout, centred)
    if psf is None:
        missing = [name for name, value in wave.items() if value is None]
        if missing:
            raise ValueError(f"give psf=, or the gradient wave: {', '.join(missing)} missing")
        spatial_ndim = _grid_ndim(sensitivities, image_shape, kernels, ndim)
        encodes = tuple(image_shape)[len(image_shape) - spatial_ndim : -1]
        psf = _wave_psf(readout, encodes, offset=offset, delay=delay, scale=scale, **wave)
    elif (
        any(value is not None for value in wave.values())
        or offset != 0.0
        or delay != 0.0
        or scale != 1.0
    ):
        raise ValueError(
            "psf= is the point-spread function the gradient wave would make; give one or the other"
        )

    return _WaveNative(
        sensitivities,
        psf,
        image_shape,
        readout,
        pattern,
        positions,
        basis,
        centred,
        toeplitz,
        kernels=kernels,
        coil_batch=coil_batch,
        device=device,
        ndim=ndim,
    )


def FieldCorrected(  # noqa: N802  (it is a constructor)
    encoding: LinearOperator,
    field_map: torch.Tensor | None = None,
    readout_time: torch.Tensor | None = None,
    *,
    mask: torch.Tensor | None = None,
    segments: int = -1,
    method: str = "svd",
    coefficients: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> LinearOperator:
    r"""Off-resonance-corrected encoding operator, by time segmentation.

    A voxel off resonance by :math:`f` accrues phase :math:`e^{+i 2 \pi f t}`
    at sample time :math:`t`.  Time segmentation approximates the exact
    operator by

    .. math::

        A = \sum_{l=1}^{L} \operatorname{diag}(b_l) \, E \,
            \operatorname{diag}(c_l)

    for any encoding :math:`E` (:func:`~bartorch.linop.CartesianSense`,
    :func:`~bartorch.linop.WaveSense`,
    :class:`~bartorch.linop.NoncartesianSense`); the non-Cartesian case is
    mirtorch's ``Gmri``.  The coefficients are fitted by ``mri-nufft``.

    Parameters
    ----------
    encoding : LinearOperator
        Encoding without off-resonance.
    field_map : tensor, default=None
        Off-resonance in Hz, broadcastable to the encoding's domain.
    readout_time : tensor, default=None
        Sample times in s, broadcastable to the encoding's codomain.
    mask : tensor, default=None
        Support of the field map; the fit weights the field-map histogram by
        it.  ``None`` is everywhere.
    segments : int, default=-1
        Number of terms :math:`L`; -1 lets ``mri-nufft`` choose from the
        field-map range and the readout length.
    method : {"svd", "mti", "mfi"}, default='svd'
        ``mri-nufft`` factorization.
    coefficients : tuple of tensor, default=None
        Precomputed ``(b, c)`` of shapes ``(L, *codomain)`` and
        ``(L, *domain)``, up to broadcasting; replaces the fit, and
        ``field_map`` and ``readout_time`` are not needed.

    Returns
    -------
    LinearOperator

    Raises
    ------
    ValueError
        When neither ``coefficients`` nor both ``field_map`` and
        ``readout_time`` are given, when ``b`` and ``c`` differ in term
        count, or when the field map has a single value under the mask.

    Notes
    -----
    Over a :class:`~bartorch.linop.NoncartesianSense` without basis, sets or
    encoding axes, with sample weights varying along the shots and the
    readout only, the sum is lowered to one operator: the spatial weights
    expand the image to one image per segment, the sample weights act as a
    basis over the samples, and the normal is a Toeplitz convolution per pair
    of segments.

    Over :func:`~bartorch.linop.CartesianSense` with a pattern or a basis,
    and over :func:`~bartorch.linop.WaveSense`, the segments are applied
    around each slab's transform in the coil-slab loop, and the normal is the
    forward and adjoint applications.

    Otherwise, or when the weights vary along the batches, coils, sets or
    coefficients, the result is BART's sum of chains, and
    ``plan.contraction`` is ``"chained"``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> kspace = tools.phantom(32, coils=4, kspace=True)
    >>> maps = tools.ecalib(kspace, maps=1)[:, 0]
    >>> E = linop.CartesianSense(maps, (32, 32))
    >>> field = torch.linspace(-20.0, 20.0, 32).expand(32, 32)   # Hz
    >>> times = torch.linspace(0, 5e-3, 32).expand(32, 32)       # s, per sample
    >>> A = linop.FieldCorrected(E, field, readout_time=times, segments=4)
    >>> A.ishape, A.oshape
    ((32, 32), (4, 32, 32))
    """
    if coefficients is None:
        if field_map is None or readout_time is None:
            raise ValueError("give a field map and readout times, or coefficients")
        b, c = _fit_coefficients(encoding, field_map, readout_time, mask, segments, method)
    else:
        b, c = (as_operand(t, tuple(t.shape), "coefficients") for t in coefficients)
        if b.shape[0] != c.shape[0]:
            raise ValueError(f"{b.shape[0]} sample weights against {c.shape[0]} spatial ones")

    from bartorch.linop import _plan as plan

    samples = _per_segment(b, encoding.oshape, "sample weights")
    voxels = _per_segment(c, encoding.ishape, "spatial weights")
    return plan.build(plan.Contract(encoding, samples, voxels))


#: Histogram bins of the field map that the segment factors are fitted over.
#: Fixed rather than left to mri-nufft, whose automatic choice bins coarsely
#: enough to change exp(i w t) by up to 5 %.
FIELD_MAP_BINS = 1024


def _fit_coefficients(encoding, field_map, readout_time, mask, segments, method):
    """``mri-nufft``'s factorization, in the shapes this operator needs.

    Everything stays at the rank the operator works at.  Squeezing the axes
    the field map or the readout times have only one of would line them up
    against the wrong axes of the operator on the way back, which is a wrong
    answer rather than an error.
    """
    import numpy as np
    from mrinufft.extras import get_orc_factorization

    voxels = _broadcastable(torch.as_tensor(field_map), encoding.ishape, "field_map")
    samples = _broadcastable(torch.as_tensor(readout_time), encoding.oshape, "readout_time")

    flat_map = voxels.reshape(-1).cpu().numpy().astype(np.float32)
    flat_times = samples.reshape(-1).cpu().numpy().astype(np.float32)
    support = (
        np.ones(flat_map.shape, dtype=bool)
        if mask is None
        else torch.as_tensor(mask).reshape(-1).cpu().numpy().astype(bool)
    )

    # The fit bins the field map and solves over the bin centres, so a map
    # with one value in it has one bin and nothing to interpolate between:
    # mri-nufft fails inside its own reshape.  Say what happened instead.
    # np.ptp rather than the array method, which numpy 2 removed.
    if flat_map[support].size and 0.0 == float(np.ptp(flat_map[support])):
        raise ValueError(
            "a field map with one value has nothing to segment: the off-resonance is a "
            "single phase, so demodulate the samples or chain one Diagonal instead"
        )

    b, c, _ = get_orc_factorization(method)(
        flat_map, flat_times, support, L=segments, n_bins=FIELD_MAP_BINS
    )

    # b arrives as (samples, L) and c as (L, voxels); both take the leading
    # segment axis and the shape they were fitted over.
    # A fresh copy: a contiguous view of one segment can keep a negative
    # stride on its unit axis, which torch refuses.
    b = torch.from_numpy(np.asarray(b).T.copy(order="C")).reshape(-1, *samples.shape)
    c = torch.from_numpy(np.asarray(c).copy(order="C")).reshape(-1, *voxels.shape)
    return b.to(torch.complex64), c.to(torch.complex64)
