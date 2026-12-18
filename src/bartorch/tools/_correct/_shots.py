"""Shot-to-shot phase of segmented acquisitions: the MUSE encoding and its phase fit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from bartorch import linop

__all__ = [
    "estimate_shot_phases",
    "shot_encoding",
    "shot_phase_basis",
    "shot_residual",
]


def shot_encoding(encoding, masks: torch.Tensor, phases: torch.Tensor) -> linop.LinearOperator:
    r"""Encoding of a segmented acquisition whose shots each multiply the image by their own phase.

    :math:`\sum_s \mathrm{diag}(M_s)\, E\, \mathrm{diag}(c_s)`, built as
    :class:`~bartorch.linop.FieldCorrected` with its coefficients given: shot
    :math:`s` reads the lines :math:`M_s` of the image times its phase
    :math:`c_s`, as MUSE encodes them (Chen et al., NeuroImage 2013,
    doi:10.1016/j.neuroimage.2013.01.076).

    Parameters
    ----------
    encoding : bartorch.linop.CartesianSense
        Encoding of the image grid ``(..., y, x)``; ``(y, x)`` for one partition.
    masks : torch.Tensor
        ``(shots, ..., y)`` booleans, the lines each shot placed: the image
        grid without its readout, a plane given as one partition or none.
    phases : torch.Tensor
        ``(shots, ..., y, x)`` unit-magnitude phases on the image grid.

    Returns
    -------
    bartorch.linop.LinearOperator

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> image = tools.phantom(8).expand(1, 8, 8).contiguous()
    >>> maps = torch.ones(2, 1, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 1, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> basis = shot_phase_basis((1, 8, 8), 1)
    >>> phases = torch.einsum("st,tzyx->szyx", torch.tensor([[0.0] * 3, [0.2, -0.1, 0.1]]), basis)
    >>> encoding = linop.CartesianSense(maps[:, 0], (8, 8))
    >>> segmented = shot_encoding(encoding, masks, torch.exp(1j * phases))
    >>> kspace = segmented(image.reshape(8, 8)).reshape(2, 1, 8, 8)
    >>> kspace.shape
    torch.Size([2, 1, 8, 8])
    """
    from bartorch import linop

    grid = tuple(encoding.ishape)
    count = int(masks.shape[0])
    rows = masks.reshape(count, 1, *grid[:-1], 1).expand(count, 1, *grid)
    weights = rows.to(torch.complex64).contiguous()
    phases = phases.reshape(count, *grid).to(torch.complex64).contiguous()
    return linop.FieldCorrected(encoding, coefficients=(weights, phases))


def shot_phase_basis(shape: tuple[int, int, int], order: int) -> torch.Tensor:
    """Legendre products in ``y`` and ``x`` of total degree at most ``order``, per partition.

    The polynomials run over ``[-1, 1]`` across the field of view, so a shot's
    phase is fitted to each partition (each band of a multiband unit) on its
    own.

    Parameters
    ----------
    shape : tuple of int
        ``(z, y, x)`` image grid.
    order : int
        Largest total degree.

    Returns
    -------
    torch.Tensor
        ``(z * terms, z, y, x)`` float32 functions, ``terms`` the
        ``(order + 1) (order + 2) / 2`` products.

    Raises
    ------
    ValueError
        If ``order`` is negative.

    Examples
    --------
    >>> from bartorch import tools
    >>> shot_phase_basis((1, 8, 8), 1).shape
    torch.Size([3, 1, 8, 8])
    """
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    planes, rows, columns = shape
    y = torch.linspace(-1.0, 1.0, rows)
    x = torch.linspace(-1.0, 1.0, columns)

    def legendre(degree, t):
        low, high = torch.ones_like(t), t
        if degree == 0:
            return low
        for n in range(1, degree):
            low, high = high, ((2 * n + 1) * t * high - n * low) / (n + 1)
        return high

    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    basis = torch.zeros((planes * len(terms), *shape))
    for plane in range(planes):
        for index, (i, j) in enumerate(terms):
            basis[plane * len(terms) + index, plane] = (
                legendre(i, y)[:, None] * legendre(j, x)[None]
            )
    return basis


def _axes(maps: torch.Tensor) -> tuple[int, ...]:
    return (-1, -2, -3) if maps.shape[1] > 1 else (-1, -2)


def _forward(maps, mask, images):
    from bartorch._fourier import fft

    coils = maps * images.unsqueeze(-4)
    return fft(coils, _axes(maps), unitary=True) * mask[..., None]


def _adjoint(maps, mask, kspace):
    from bartorch._fourier import fft

    lines = kspace * mask[..., None]
    images = fft(lines, _axes(maps), inverse=True, unitary=True)
    return (maps.conj() * images).sum(dim=-4)


def shot_residual(
    kspace: torch.Tensor,
    maps: torch.Tensor,
    masks: torch.Tensor,
    image: torch.Tensor,
    phases: torch.Tensor,
) -> float:
    """Data residual of ``image`` under the shot ``phases``, relative to the placed k-space.

    Parameters
    ----------
    kspace, maps : torch.Tensor
        ``(coils, z, y, x)`` centred k-space and coil maps.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed.
    image : torch.Tensor
        ``(z, y, x)`` complex image.
    phases : torch.Tensor
        ``(shots, z, y, x)`` phases, in rad.

    Returns
    -------
    float
        ``||sum_s M_s F S exp(i phi_s) x - M y|| / ||M y||``.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> image = tools.phantom(8).expand(1, 8, 8).contiguous()
    >>> maps = torch.ones(2, 1, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 1, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> basis = shot_phase_basis((1, 8, 8), 1)
    >>> phases = torch.einsum("st,tzyx->szyx", torch.tensor([[0.0] * 3, [0.2, -0.1, 0.1]]), basis)
    >>> encoding = linop.CartesianSense(maps[:, 0], (8, 8))
    >>> segmented = shot_encoding(encoding, masks, torch.exp(1j * phases))
    >>> kspace = segmented(image.reshape(8, 8)).reshape(2, 1, 8, 8)
    >>> shot_residual(kspace, maps, masks, image, phases) < 1e-5
    True
    """
    model = torch.zeros_like(kspace)
    for mask, phase in zip(masks, phases, strict=True):
        model = model + _forward(maps, mask.to(kspace.dtype), torch.exp(1j * phase) * image)
    placed = kspace * masks.any(dim=0)[..., None]
    return float((model - placed).norm() / placed.norm().clamp_min(1e-30))


def estimate_shot_phases(
    kspace: torch.Tensor,
    maps: torch.Tensor,
    masks: torch.Tensor,
    image: torch.Tensor,
    phases: torch.Tensor,
    basis: torch.Tensor,
    *,
    steps: int = 2,
    damping: float = 1e-3,
    terms_at_once: int = 28,
) -> torch.Tensor:
    r"""Phase each shot of a segmented acquisition adds to ``image``, relative to the first shot's.

    Shot :math:`s` reads ``kspace`` on the lines ``masks[s]`` of ``image``
    times :math:`e^{i\phi_s}`, through the SENSE encoding of ``maps``.
    Starting from ``phases``, each :math:`\phi_s` is updated by a
    closed-form constant phase adjustment followed by ``steps``
    Levenberg-damped Gauss-Newton iterations in the smooth ``basis``
    (:func:`shot_phase_basis`). The Jacobian for basis function :math:`B_k`
    is the encoding of :math:`i B_k e^{i\phi_s} x`. The final phase maps
    are expressed relative to the first shot.

    Parameters
    ----------
    kspace, maps : torch.Tensor
        ``(coils, z, y, x)`` centred k-space and coil maps.
    masks : torch.Tensor
        ``(shots, z, y)`` booleans, the lines each shot placed.
    image : torch.Tensor
        ``(z, y, x)`` complex image the shots are fitted against.
    phases : torch.Tensor
        ``(shots, z, y, x)`` starting phases, in rad.
    basis : torch.Tensor
        ``(terms, z, y, x)`` real functions the phases move along.
    steps : int, default=2
        Gauss-Newton steps per shot.
    damping : float, default=1e-3
        Levenberg damping, a fraction of the mean curvature.
    terms_at_once : int, default=28
        Basis functions carried through the encoding at once while the
        curvature is built; each holds the coils times the volume.

    Returns
    -------
    torch.Tensor
        ``(shots, z, y, x)`` float32 phases, the first zero.

    Examples
    --------
    >>> import torch
    >>> from bartorch import linop, tools
    >>> image = tools.phantom(8).expand(1, 8, 8).contiguous()
    >>> maps = torch.ones(2, 1, 8, 8, dtype=torch.complex64) / 2**0.5
    >>> masks = torch.zeros(2, 1, 8, dtype=torch.bool)
    >>> masks[0, :, 0::2], masks[1, :, 1::2] = True, True
    >>> basis = shot_phase_basis((1, 8, 8), 1)
    >>> phases = torch.einsum("st,tzyx->szyx", torch.tensor([[0.0] * 3, [0.2, -0.1, 0.1]]), basis)
    >>> encoding = linop.CartesianSense(maps[:, 0], (8, 8))
    >>> segmented = shot_encoding(encoding, masks, torch.exp(1j * phases))
    >>> kspace = segmented(image.reshape(8, 8)).reshape(2, 1, 8, 8)
    >>> start = torch.zeros_like(phases)
    >>> fitted = estimate_shot_phases(kspace, maps, masks, image, start, basis)
    >>> fitted.shape
    torch.Size([2, 1, 8, 8])
    """
    phases = phases.clone()
    terms = basis.shape[0]
    flat = basis.reshape(terms, -1)
    for shot in range(masks.shape[0]):
        mask = masks[shot].to(kspace.dtype)
        data = kspace * mask[..., None]
        shifted = torch.exp(1j * phases[shot]) * image
        model = _forward(maps, mask, shifted)
        phases[shot] += float(torch.angle((model.conj() * data).sum()))
        for _ in range(steps):
            shifted = torch.exp(1j * phases[shot]) * image
            residual = _forward(maps, mask, shifted) - data
            slope = (shifted.conj() * _adjoint(maps, mask, residual)).imag
            gradient = flat @ slope.reshape(-1)
            curvature = torch.cat(
                [
                    flat
                    @ (
                        shifted.conj()
                        * _adjoint(maps, mask, _forward(maps, mask, 1j * chunk * shifted))
                    )
                    .imag.reshape(chunk.shape[0], -1)
                    .T
                    for chunk in basis.split(terms_at_once)
                ],
                dim=1,
            )
            curvature = 0.5 * (curvature + curvature.T)
            curvature = curvature + damping * torch.trace(curvature) / terms * torch.eye(
                terms, device=curvature.device
            )
            step = torch.linalg.solve(curvature.double(), -gradient.double())
            phases[shot] += (step.float() @ flat).reshape(phases.shape[1:])
    return (phases - phases[:1]).float()


class ShotPhaseModel:
    """Shot-dependent phase model for segmented Cartesian acquisitions.

    Phase maps are real radians relative to shot zero. The smooth basis is
    fitted on the spatial image grid and shared by successive estimates.

    Parameters
    ----------
    maps : torch.Tensor
        Coil sensitivity maps.
    masks : torch.Tensor
        Boolean shot sampling masks.
    order : int, default=2
        Smooth polynomial basis order.
    device : torch.device or str, default=None
        Device, or the maps' device.

    Examples
    --------
    >>> import torch
    >>> from bartorch.tools import ShotPhaseModel
    >>> maps = torch.ones(2, 4, 8, 8, dtype=torch.complex64)
    >>> masks = torch.zeros(2, 4, 8, dtype=torch.bool)
    >>> masks[0, :, ::2], masks[1, :, 1::2] = True, True
    >>> model = ShotPhaseModel(maps, masks)
    >>> tuple(model.basis.shape[1:])
    (4, 8, 8)
    """

    def __init__(self, maps, masks, order=2, *, device=None):
        self.maps = torch.as_tensor(maps)
        if device is not None:
            self.maps = self.maps.to(device)
        self.masks = torch.as_tensor(masks, dtype=torch.bool).to(self.maps.device)
        self.basis = shot_phase_basis(tuple(self.maps.shape[1:]), order).to(self.maps.device)

    @classmethod
    def from_basis(cls, maps, masks, basis, *, device=None):
        """Use an externally supplied phase basis on the image grid.

        Parameters
        ----------
        maps : torch.Tensor
            Coil sensitivity maps.
        masks : torch.Tensor
            Boolean shot sampling masks.
        basis : torch.Tensor
            Real phase basis functions on the image grid.
        device : torch.device or str, default=None
            Device, or the maps' device.

        Returns
        -------
        ShotPhaseModel
            Model with the supplied basis.
        """
        obj = cls.__new__(cls)
        obj.maps = torch.as_tensor(maps)
        if device is not None:
            obj.maps = obj.maps.to(device)
        obj.masks = torch.as_tensor(masks, dtype=torch.bool).to(obj.maps.device)
        obj.basis = torch.as_tensor(basis).to(obj.maps.device)
        if tuple(obj.basis.shape[1:]) != tuple(obj.maps.shape[1:]):
            raise ValueError("basis grid must match the maps")
        return obj

    def estimate(self, kspace, image, initial=None, **options):
        """Estimate shot phase maps in radians against a reference image.

        Parameters
        ----------
        kspace : torch.Tensor
            Measured coil k-space.
        image : torch.Tensor
            Reference image.
        initial : torch.Tensor, default=None
            Initial phase maps in radians, or zeros.
        options : dict
            Fit steps, damping and basis batch size.

        Returns
        -------
        torch.Tensor
            Shot phase maps in radians.
        """
        if initial is None:
            initial = torch.zeros(
                (self.masks.shape[0], *self.maps.shape[1:]), device=self.maps.device
            )
        return estimate_shot_phases(
            kspace, self.maps, self.masks, image, initial, self.basis, **options
        )

    def residual(self, kspace, image, phases):
        """Relative data residual of an image and shot phases in radians.

        Parameters
        ----------
        kspace : torch.Tensor
            Measured coil k-space.
        image : torch.Tensor
            Reference image.
        phases : torch.Tensor
            Shot phase maps in radians.

        Returns
        -------
        float
            Relative data residual.
        """
        return shot_residual(kspace, self.maps, self.masks, image, phases)

    def encoding(self, phases, encoding=None):
        """Bind shot phase maps in radians to a Cartesian SENSE encoding.

        Parameters
        ----------
        phases : torch.Tensor
            Shot phase maps in radians.
        encoding : LinearOperator, default=None
            Base encoding, or Cartesian SENSE.

        Returns
        -------
        LinearOperator
            Shot-dependent phase encoding.
        """
        from bartorch import linop

        if encoding is None:
            encoding = linop.CartesianSense(self.maps, tuple(self.maps.shape[1:]))
        return shot_encoding(encoding, self.masks, torch.exp(1j * phases))

    @staticmethod
    def correct_coil_kspace(kspace, masks, phasors, *, iterations=20):
        """Remove shot-dependent phase from each coil before coil combination.

        Input k-space has shape (coils, z, y, x), masks select the
        acquired phase-encode rows of each shot, and phasors are
        unit-magnitude complex image-domain phase factors. The solution
        minimizes the multi-shot least-squares residual independently for
        each coil, returning phase-corrected k-space on the original grid.

        Parameters
        ----------
        kspace : torch.Tensor
            Measured coil k-space.
        masks : torch.Tensor
            Boolean phase-encode row masks.
        phasors : torch.Tensor
            Unit-magnitude complex shot phase maps.
        iterations : int, default=20
            Maximum conjugate-gradient iterations.

        Returns
        -------
        torch.Tensor
            Phase-corrected coil k-space.
        """
        from bartorch import linop, optim

        shape = tuple(kspace.shape)
        axes = (-1, -2, -3) if shape[1] > 1 else (-1, -2)
        transform = linop.FFT(shape, axes)
        shots = []
        for mask, phase in zip(masks, phasors, strict=True):
            select = linop.Diagonal(mask.to(kspace.dtype)[None, ..., None].contiguous(), shape)
            rotate = linop.Diagonal(phase[None].to(kspace.dtype).contiguous(), shape)
            shots.append(select @ transform @ rotate)
        data = torch.stack([kspace * mask.to(kspace.dtype)[..., None] for mask in masks])
        images = transform.H(kspace.contiguous())
        solved = optim.cg(data.contiguous(), linop.stack(shots), x0=images, maxiter=int(iterations))
        return transform(solved.reshape(shape).contiguous()).reshape(shape)
