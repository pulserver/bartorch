"""Trajectories and sampling patterns."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from bartorch import _call, _options
from bartorch._call import curated
from bartorch._dispatch import dispatch

__all__ = ["traj"]


@curated("traj")
def traj(
    *,
    readout: int | None = None,
    spokes: int | None = None,
    frames: int | None = None,
    radial: bool = False,
    golden: bool = False,
    turns: int | None = None,
    oversampling: bool = False,
    **extra,
) -> torch.Tensor:
    """k-space trajectory in grid units, Cartesian or radial.

    Parameters
    ----------
    readout : int, default=None
        Samples per readout; BART's default is 128.
    spokes : int, default=None
        Readouts per frame; BART's default is 128.
    frames : int, default=None
        Number of frames along BART's time axis, each rotated by a fraction of
        the angular increment (BART's ``turns``); radial only.
    radial : bool, default=False
        Radial spokes rather than Cartesian lines.
    golden : bool, default=False
        Golden-angle increment between spokes; implies ``radial``.
    turns : int, default=None
        Simultaneous multi-slice factor: partitions along BART's slice axis
       ; radial only.
    oversampling : bool, default=False
        Correct the transverse gradient error of a radial trajectory.
        Readout oversampling is ``traj -o``, passed as ``o=factor``.
    **extra
        Further BART ``traj`` options, by name.

    Returns
    -------
    torch.Tensor
        Coordinates ``(..., spokes, readout, 3)`` in grid units, with leading
        ``frames`` and ``turns`` axes when they exceed one.

    Notes
    -----
    The returned coordinates are the layout every non-Cartesian transform in this package
    takes.

    Examples
    --------
    >>> trajectory = traj(readout=256, spokes=64, radial=True, golden=True)
    """
    flags: dict = _options.words_only("traj", extra)
    for keyword, value in (("x", readout), ("y", spokes), ("t", frames), ("m", turns)):
        if value is not None:
            flags[keyword] = value
    if radial:
        flags["r"] = True
    if golden:
        flags["G"] = True
    if oversampling:
        flags["O"] = True
    return dispatch("traj", [], None, **flags)


#: Commands in this section without a hand-written wrapper, built from the catalogue.
_DERIVED = (
    "bin",
    "estdelay",
    "estdims",
    "grid",
    "grog",
    "pattern",
    "poisson",
    "psf",
    "raga",
    "rmfreq",
    "ssa",
    "trajcor",
    "upat",
    "wavepsf",
)

#: The Examples section of each derived wrapper's docstring.
_EXAMPLES = {
    "bin": """
>>> import torch
>>> from bartorch import tools

>>> label = (torch.arange(8.0) % 2).reshape(8, 1).to(torch.complex64)
>>> src = torch.arange(8.0).reshape(8, 1).to(torch.complex64)
>>> tools.bin(label, src, cluster_axis=-1).real
tensor([[0., 2., 4., 6.],
        [1., 3., 5., 7.]])
""",
    "estdelay": """
>>> from bartorch import tools
>>> traj = tools.traj(readout=32, spokes=21, radial=True, golden=False)
>>> kspace = tools.phantom(traj=traj)
>>> tuple(round(abs(d), 3) for d in tools.estdelay(traj, kspace))
(0.0, 0.0, 0.0)
""",
    "estdims": """
>>> from bartorch import tools
>>> tools.estdims(tools.traj(readout=32, spokes=48, radial=True))
(32, 32, 1)
""",
    "grid": """
>>> from bartorch import tools
>>> grid = tools.grid(size=(4, 4, 1))
>>> grid.shape
torch.Size([4, 4, 4])
>>> grid[0, :, 0].real   # coordinates along the first axis, centred on zero
tensor([-0.5000, -0.2500,  0.0000,  0.2500])
""",
    "grog": """
>>> from bartorch import tools
>>> traj = tools.traj(readout=32, spokes=32, radial=True)
>>> kspace = tools.phantom(coils=4, traj=traj)
>>> import torch
>>> on_grid = torch.complex(traj.real.round(), traj.imag)
>>> gridded = tools.grog(traj, kspace, on_grid)
>>> gridded.shape
torch.Size([4, 32, 32, 1])
>>> round(float(gridded.norm() / kspace.norm()), 1)   # the data's energy is carried to the grid
1.2
""",
    "pattern": """
>>> import torch
>>> from bartorch import tools
>>> kspace = tools.phantom(16, coils=2, kspace=True)
>>> kspace[..., ::2, :] = 0
>>> tools.pattern(kspace).real.sum()
tensor(128.)
""",
    "poisson": """
>>> from bartorch import tools
>>> mask = tools.poisson(size_y=32, size_z=32, acceleration_y=2.0, acceleration_z=2.0, seed=1)
>>> mask.shape
torch.Size([32, 32, 1])
>>> round(float(mask.real.mean()), 2)   # sampled fraction, about 1 / acceleration of 4
0.25
""",
    "psf": """
>>> from bartorch import tools
>>> psf = tools.psf(tools.traj(readout=16, spokes=16, radial=True))
>>> psf.shape
torch.Size([16, 16])
>>> divmod(int(psf.abs().argmax()), 16)   # the peak is at the centre
(8, 8)
""",
    "raga": """
>>> from bartorch import tools
>>> tools.raga(5).real.flatten()
tensor([0., 3., 1., 4., 2.])
""",
    "rmfreq": """
The centre sample of sixteen spokes over time (BART's time axis, the eleventh
from the end), and the spoke directions:

>>> import math, torch
>>> from bartorch import tools
>>> angle = torch.linspace(0, 2 * math.pi, 16)
>>> traj = torch.zeros(16, *(1,) * 9, 3, dtype=torch.complex64)
>>> traj[..., 0] = torch.cos(angle).reshape(16, *(1,) * 9)
>>> traj[..., 1] = torch.sin(angle).reshape(16, *(1,) * 9)
>>> centre = (1 + 0.1 * torch.cos(angle)).to(torch.complex64).reshape(16, *(1,) * 10)
>>> corrected = tools.rmfreq(traj, centre)
>>> corrected.shape
torch.Size([16, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
>>> corrected.real.flatten()[:3].round(decimals=2)
tensor([0.6000, 0.9000, 1.1400])
""",
    "ssa": """
>>> import torch
>>> from bartorch import tools
>>> t = torch.linspace(0, 6.28, 64)
>>> signal = torch.stack([torch.sin(t), torch.cos(t)], -1).to(torch.complex64)
>>> eofs = tools.ssa(signal, window=8)
>>> eofs.shape
torch.Size([2, 2])
>>> eofs.abs().round(decimals=2)   # two unit-norm components of equal weight
tensor([[0.7100, 0.7100],
        [0.7100, 0.7100]])
""",
    "trajcor": """
>>> from bartorch import tools
>>> traj = tools.traj(readout=16, spokes=8, radial=True)
>>> corrected = tools.trajcor(traj, delays=(0.3, -0.1, 0.0))
>>> corrected.shape
torch.Size([8, 16, 3])
>>> round(float((corrected - traj).abs().max()), 1)   # largest shift, in samples
0.3
""",
    "upat": """
>>> from bartorch import tools
>>> tools.upat(size_y=8, size_z=1, undersampling_y=2, centre=2).real.flatten()
tensor([1., 0., 1., 1., 1., 1., 1., 0.])
""",
    "wavepsf": """
>>> from bartorch import tools
>>> psf = tools.wavepsf(readout_points=64, phase_points=16, cycles=4)
>>> psf.shape
torch.Size([16, 64])
>>> round(float(psf.abs().min()), 3), round(float(psf.abs().max()), 3)   # phase only
(1.0, 1.0)
""",
}

for _name in _DERIVED:
    globals()[_name] = _call.build(_name, __name__, examples=_EXAMPLES[_name])
del _name

__all__ = [*__all__, *_DERIVED]
