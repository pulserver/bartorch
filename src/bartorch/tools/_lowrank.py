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
>>> low_rank = torch.randn(16, 1).to(torch.complex64) @ torch.randn(1, 16).to(torch.complex64)
>>> tools.lrmatrix(low_rank.reshape(1, 16, 16), maxiter=10).shape[-2:]
torch.Size([16, 16])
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
