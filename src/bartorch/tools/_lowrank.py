"""Low-rank completion: k-space and image series completed by a rank constraint alone."""

from __future__ import annotations

from bartorch import _call

__all__: list[str] = []

#: Commands in this section without a hand-written wrapper, built from the catalogue.
_DERIVED = ("lrmatrix", "sake")

#: The Examples section of each derived wrapper's docstring.
_EXAMPLES = {
    "lrmatrix": """
>>> import torch
>>> from bartorch import tools
>>> _ = torch.manual_seed(0)
>>> matrix = torch.ones(20, 20, dtype=torch.complex64)   # rank one
>>> measured = matrix * (torch.rand(20, 20) > 0.5)       # half of the entries
>>> completed = tools.lrmatrix(measured, min_block_size=20)
>>> float((measured - matrix).norm() / matrix.norm()) > 0.5   # the missing half
True
>>> float((completed - matrix).norm() / matrix.norm()) < 0.01  # recovered from the rank
True
""",
    "sake": """
>>> import torch
>>> from bartorch import tools
>>> _ = torch.manual_seed(1)
>>> full = tools.phantom(40, coils=4, kspace=True)
>>> sampled = (torch.rand(1, 1, 40, 40) < 0.5).to(torch.complex64)   # random half
>>> sampled[..., 15:25, 15:25] = 1                                    # and the centre
>>> measured = full * sampled
>>> completed = tools.sake(measured, iterations=5)
>>> error = lambda k: float((k - full).norm() / full.norm())
>>> error(completed) < error(measured)   # closer to the full data than zero-filling
True
""",
}

for _name in _DERIVED:
    globals()[_name] = _call.build(_name, __name__, examples=_EXAMPLES[_name])
del _name

__all__ = [*__all__, *_DERIVED]
