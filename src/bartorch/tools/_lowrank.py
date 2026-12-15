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
>>> torch.manual_seed(0)  # doctest: +ELLIPSIS
<torch._C.Generator ...>
>>> matrix = torch.ones(20, 20, dtype=torch.complex64)   # rank one
>>> measured = matrix * (torch.rand(20, 20) > 0.5)       # half of the entries
>>> completed = tools.lrmatrix(measured, min_block_size=20)
>>> float((measured - matrix).norm() / matrix.norm()) > 0.5   # the missing half
True
>>> float((completed - matrix).norm() / matrix.norm()) < 0.01  # recovered from the rank
True
""",
    "sake": """
>>> from bartorch import tools
>>> kspace = tools.phantom(24, coils=4, kspace=True)
>>> kspace[..., ::3, :] = 0
>>> tools.sake(kspace, iterations=5).shape
torch.Size([4, 1, 24, 24])
""",
}

for _name in _DERIVED:
    globals()[_name] = _call.build(_name, __name__, examples=_EXAMPLES[_name])
del _name

__all__ = [*__all__, *_DERIVED]
