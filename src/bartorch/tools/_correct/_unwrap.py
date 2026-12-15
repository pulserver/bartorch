"""Spatial phase unwrapping: Laplacian (Schofield and Zhu 2003) and ROMEO (Dymerska et al. 2021).

The ROMEO unwrap is quality-guided region growing found as a maximum spanning
forest by Boruvka's algorithm, in parallel on any torch device; it is the
``method="tree"`` unwrap of fast-qsm (MIT, M. Cencini).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

__all__ = ["laplacian_unwrap", "romeo_unwrap"]

_TWO_PI = 2.0 * math.pi
_ID_BITS = 40
_ID_MASK = (1 << _ID_BITS) - 1


def _wrap(x: torch.Tensor) -> torch.Tensor:
    return x - _TWO_PI * torch.floor((x + math.pi) / _TWO_PI)


def _linearity(a, b, c):
    return (1.0 - _wrap(a - 2 * b + c).abs() / 2.0).clamp_min(0.0)


def _edge_weights(
    phase: torch.Tensor, magnitude: torch.Tensor | None, mask: torch.Tensor | None
) -> torch.Tensor:
    """ROMEO's edge weights in 1..255 (0: no edge), ``(3, *shape)`` uint8, from v to v + e_axis."""
    p = phase.double()
    shape = tuple(p.shape)
    inside = torch.ones(shape, dtype=torch.bool, device=p.device) if mask is None else mask.bool()
    half_max = 1.0
    mag = None
    if magnitude is not None:
        mag = magnitude.double()
        vals = magnitude[inside & torch.isfinite(magnitude)].float()
        if vals.numel():
            k = int(0.95 * float(vals.numel() - 1))
            half_max = 0.5 * float(torch.kthvalue(vals.cpu(), k + 1).values) + 1e-12
    out = torch.zeros((3, *shape), dtype=torch.uint8, device=p.device)
    for d in range(3):
        n = shape[d]
        if n < 2:
            continue

        def sl(x, a, b, d=d):
            return x.narrow(d, a, b)

        pv, pu = sl(p, 0, n - 1), sl(p, 1, n - 1)
        q = 0.1 + 0.9 * (1.0 - _wrap(pu - pv).abs() / math.pi)
        behind = torch.full_like(pv, 0.9)
        ahead = torch.full_like(pv, 0.9)
        if n >= 3:
            sl(behind, 1, n - 2).copy_(
                _linearity(sl(p, 0, n - 2), sl(p, 1, n - 2), sl(p, 2, n - 2))
            )
            sl(ahead, 0, n - 2).copy_(_linearity(sl(p, 0, n - 2), sl(p, 1, n - 2), sl(p, 2, n - 2)))
        q = q * (0.1 + 0.9 * behind * ahead)
        if mag is not None:
            a, b = sl(mag, 0, n - 1), sl(mag, 1, n - 1)
            small, big = torch.minimum(a, b), torch.maximum(a, b)
            mc = torch.where(big > 1e-12, (small / big) * (small / big), torch.zeros_like(big))
            q = q * (0.1 + 0.9 * mc)
            q = q * (0.1 + 0.9 * (0.5 + 0.5 * torch.clamp(small / half_max, max=1.0)))
        w = 1 + torch.floor(254.0 * q + 0.5)  # lround of a positive value
        ok = sl(inside, 0, n - 1) & sl(inside, 1, n - 1)
        sl(out[d], 0, n - 1).copy_(torch.where(ok, w, torch.zeros_like(w)).to(torch.uint8))
    return out


def _jump(parent: torch.Tensor, value: torch.Tensor | None = None, op=torch.add):
    """Pointer jumping to the roots (parent[r] == r), synchronously: returns (roots, value
    combined along each path with `op`, the root's own value excluded)."""
    while True:
        gp = parent[parent]
        if value is not None:
            value = torch.where(parent != gp, op(value, value[parent]), value)
        if torch.equal(gp, parent):
            return parent, value
        parent = gp


def _edges(w: torch.Tensor, strides, chunk: int):
    """Yield (eid, a, b, weight) of the edges with weight, a slab of voxels at a time."""
    n = w.shape[1]
    for d in range(3):
        for lo in range(0, n, chunk):
            wd = w[d, lo : lo + chunk]
            a = torch.nonzero(wd).flatten()
            wt = wd[a].long()
            a += lo
            yield d * n + a, a, a + strides[d], wt


def _romeo_tree(
    phase: torch.Tensor,
    magnitude: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    return_reliability: bool = False,
    chunk: int = 1 << 24,
):
    dev = phase.device
    shape = tuple(phase.shape)
    n = phase.numel()
    if n >= 1 << (_ID_BITS - 2):
        raise ValueError("volume too large for romeo_unwrap")
    w = _edge_weights(phase, magnitude, mask).reshape(3, n)
    strides = (shape[1] * shape[2], shape[2], 1)
    pf = phase.reshape(-1).float()
    vidx = torch.arange(n, device=dev)

    def offset(a, b):
        # Integer 2 pi offset of a relative to b along an edge: n(a) = n(b) + r(a, b).
        return torch.round((pf[b].double() - pf[a].double()) / _TWO_PI).to(torch.int32)

    # Boruvka: comp[v] its component's root; off[v] = n(v) - n(root).
    comp = vidx.clone()
    off = torch.zeros(n, dtype=torch.int32, device=dev)
    tree = torch.zeros(3 * n, dtype=torch.bool, device=dev)
    while True:
        best = torch.zeros(n, dtype=torch.long, device=dev)
        for e, a, b, wt in _edges(w, strides, chunk):
            ca, cb = comp[a], comp[b]
            x = ca != cb
            if bool(x.any()):
                k = (wt[x] << _ID_BITS) | e[x]
                best.scatter_reduce_(0, ca[x], k, reduce="amax")
                best.scatter_reduce_(0, cb[x], k, reduce="amax")
            del ca, cb, x
        roots = torch.nonzero(best).flatten()
        if roots.numel() == 0:
            break
        bk = best[roots]
        e = bk & _ID_MASK
        d = e // n
        a = e - d * n
        b = a + torch.tensor(strides, device=dev)[d]
        mine_a = comp[a] == roots
        x = torch.where(mine_a, a, b)
        y = torch.where(mine_a, b, a)
        other = comp[y]
        # Both sides chose the same edge: the smaller root stays a root.
        keep = ~((best[other] == bk) & (roots < other))
        x, y, other, roots = x[keep], y[keep], other[keep], roots[keep]
        tree[e[keep]] = True
        r_xy = offset(x, y)  # n(x) = n(y) + r(x, y)
        # n(root) - n(other) = (n(x) - off[x]) - (n(y) - off[y]).
        hook = vidx.clone()
        hoff = torch.zeros(n, dtype=torch.int32, device=dev)
        hook[roots] = other
        hoff[roots] = off[y] - off[x] + r_xy
        del best, bk, e, d, a, b, mine_a, x, y, other, keep, r_xy
        hook, hoff = _jump(hook, hoff)
        off += hoff[comp]
        comp = hook[comp]
        del hook, hoff

    # Seeds: the highest-quality voxel of each component (lowest index among equals).
    q = torch.zeros(n, dtype=torch.long, device=dev)
    for _, a, b, wt in _edges(w, strides, chunk):
        q.scatter_add_(0, a, wt)
        q.scatter_add_(0, b, wt)
    seeded = q > 0
    sk = (q << _ID_BITS) | (_ID_MASK - vidx)
    del q
    skey = torch.zeros(n, dtype=torch.long, device=dev)
    skey.scatter_reduce_(0, comp[seeded], sk[seeded], reduce="amax")
    seed_of = (_ID_MASK - (skey & _ID_MASK)).clamp(0, n - 1)
    nv = torch.where(skey[comp] > 0, off - off[seed_of[comp]], torch.zeros_like(off))
    del skey, seed_of, off
    out = (pf.double() + _TWO_PI * nv.double()).to(phase.dtype).reshape(shape)
    del nv
    if not return_reliability:
        return out

    # Reliability: the weakest tree edge between the first seed and each voxel of its
    # component, (w - 1) / 254; 1 at the seed, 0 in every other component.  The widest
    # path from the seed, found by joining the tree edges level by level, heaviest first.
    rel = torch.zeros(n, dtype=torch.float32, device=dev)
    if bool(seeded.any()):
        first = int(_ID_MASK - (sk[seeded].max() & _ID_MASK))
        del sk, seeded
        t = torch.nonzero(tree).flatten()
        del tree
        main = comp == comp[first]
        del comp
        tw = w.reshape(-1)[t]
        d = t // n
        ta = t - d * n
        tb = ta + torch.tensor(strides, device=dev)[d]
        keep = main[ta]
        ta, tb, tw = ta[keep], tb[keep], tw[keep]
        tw, order = torch.sort(tw, descending=True, stable=True)
        ta, tb = ta[order], tb[order]
        del t, d, keep, order, main
        levels, counts = torch.unique_consecutive(tw, return_counts=True)
        # Kruskal's merge forest: each set's root is hooked once, under a smaller root,
        # at the level it joins; no path compression, so hook levels never increase
        # going up.  The level a voxel joins the first seed is then read off at the end.
        par = vidx.clone()
        hl = torch.full((n,), 255, dtype=torch.uint8, device=dev)

        def find(x):
            while True:
                p = par[x]
                if torch.equal(p, x):
                    return x
                x = p

        start = 0
        for lev, cnt in zip(levels.tolist(), counts.tolist(), strict=True):
            sa, sb = ta[start : start + cnt], tb[start : start + cnt]
            start += cnt
            while sa.numel():
                la, lb = find(sa), find(sb)
                cross = la != lb
                if not bool(cross.any()):
                    break
                sa, sb, la, lb = sa[cross], sb[cross], la[cross], lb[cross]
                # Hook each larger root under its smallest neighbour; roots left unjoined
                # this pass (their neighbour was hooked elsewhere) are joined in the next.
                hi, lo = torch.maximum(la, lb), torch.minimum(la, lb)
                par.scatter_reduce_(0, hi, lo, reduce="amin")
                hl[hi] = lev
        del ta, tb, tw
        # The first seed's chain of ancestors, with the level each joined it: lf[c].
        chain = [first]
        while int(par[chain[-1]]) != chain[-1]:
            chain.append(int(par[chain[-1]]))
        chain_t = torch.tensor(chain, device=dev)
        lf = torch.full((n,), 255, dtype=torch.uint8, device=dev)
        lf[chain_t[1:]] = hl[chain_t[:-1]]
        on_chain = torch.zeros(n, dtype=torch.bool, device=dev)
        on_chain[chain_t] = True
        # Every voxel climbs to its first ancestor on the chain, keeping the lowest hook
        # level on the way (the last one); it joins the seed at min(that, lf[ancestor]).
        nxt = torch.where(on_chain, vidx, par)
        val = torch.where(on_chain, torch.full_like(hl, 255), hl)
        del par
        nxt, val = _jump(nxt, val, op=torch.minimum)
        lvl = torch.minimum(val, lf[nxt])
        # (w - 1) / 254 in float32 exactly as the core rounds it (the device's scalar
        # division may multiply by the reciprocal instead).
        table = torch.from_numpy((np.arange(256, dtype=np.float32) - 1) / np.float32(254))
        rel = torch.where(on_chain[nxt], table.to(dev)[lvl.long()], rel)
        rel[first] = 1.0
    return out, rel.reshape(shape)


def laplacian_unwrap(
    phase: torch.Tensor,
    ndim: int = 2,
    voxel_size: Sequence[float] | None = None,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Spatially unwrapped phase by the Laplacian method.

    Schofield and Zhu, Opt Lett 2003, doi:10.1364/OL.28.001194. The discrete
    Laplacian of the true phase is formed from the wrapped one as the sum of
    :math:`\sin(\phi_j - \phi_i)` over the neighbours of each sample, inverted
    by FFT on a periodic grid, and the result is made congruent with the
    input: the input plus the whole turns nearest to the inversion, whose free
    constant is set by the circular mean of their difference over ``weight``.

    The inversion approximates the true phase within half a turn where the
    phase changes slowly against :math:`\pi` per sample; a phase aliased
    between samples, or one changing by more than about a radian per sample
    over a region, is not recovered (:func:`romeo_unwrap` follows it further).

    Parameters
    ----------
    phase : torch.Tensor
        Wrapped phase in radians, real; its last ``ndim`` axes are unwrapped,
        any leading axes are batched.
    ndim : int, default=2
        Number of trailing spatial axes, 2 or 3.
    voxel_size : sequence of float, default=None
        Sample spacing along each spatial axis; equal spacing by default.
    weight : torch.Tensor, default=None
        Non-negative weight of each sample in the free constant (a mask or a
        reliability), broadcast against ``phase``; uniform by default.

    Returns
    -------
    torch.Tensor
        ``phase`` plus whole multiples of :math:`2\pi`, of its shape and dtype.

    Examples
    --------
    >>> import math, torch
    >>> from bartorch import tools
    >>> ramp = torch.linspace(0, 6 * math.pi, 32)[None].expand(32, 32)
    >>> wrapped = torch.angle(torch.exp(1j * ramp))
    >>> tools.laplacian_unwrap(wrapped).shape
    torch.Size([32, 32])
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    spacing = (1.0,) * ndim if voxel_size is None else tuple(float(h) for h in voxel_size)
    if len(spacing) != ndim:
        raise ValueError(f"voxel_size needs {ndim} entries, got {len(spacing)}")
    dims = tuple(range(-ndim, 0))
    real = phase.to(torch.float64)
    eigen = torch.zeros(phase.shape[-ndim:], dtype=torch.float64, device=phase.device)
    laplacian = torch.zeros_like(real)
    for axis, (length, h) in enumerate(zip(phase.shape[-ndim:], spacing, strict=True)):
        k = torch.arange(length, dtype=torch.float64, device=phase.device)
        view = [1] * ndim
        view[axis] = length
        eigen = eigen + ((2.0 * torch.cos(2.0 * math.pi * k / length) - 2.0) / h**2).reshape(view)
        for shift in (1, -1):
            laplacian = (
                laplacian + torch.sin(torch.roll(real, shift, dims=dims[axis]) - real) / h**2
            )
    inverse = torch.where(
        eigen == 0,
        torch.zeros_like(eigen),
        1.0 / torch.where(eigen == 0, torch.ones_like(eigen), eigen),
    )
    smooth = torch.fft.ifftn(torch.fft.fftn(laplacian, dim=dims) * inverse, dim=dims).real
    w = torch.ones_like(real) if weight is None else torch.broadcast_to(weight.to(real), real.shape)
    smooth = smooth + torch.angle((w * torch.exp(1j * (real - smooth))).sum(dim=dims, keepdim=True))
    return (real + 2.0 * math.pi * torch.round((smooth - real) / (2.0 * math.pi))).to(phase.dtype)


def romeo_unwrap(
    phase: torch.Tensor,
    magnitude: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    return_reliability: bool = False,
):
    r"""Spatially unwrapped phase by ROMEO's quality-guided region growing.

    Dymerska et al., Magn Reson Med 2021, doi:10.1002/mrm.28563. Each edge
    between neighbouring voxels is weighted by ROMEO's phase coherence,
    phase linearity and, with ``magnitude``, magnitude coherence; the phase is
    unwrapped along the maximum spanning forest of those weights, from the
    voxel of highest summed weight in each connected component. The forest
    is found by Boruvka's algorithm, in parallel on the input's device; where
    edge weights tie, in noise, a voxel can land :math:`2\pi` away from what
    serial region growing gives. Memory is about 33 bytes per voxel.

    Parameters
    ----------
    phase : torch.Tensor
        ``(z, y, x)`` wrapped phase in radians, real. A 2D phase is passed
        with a leading axis of length 1.
    magnitude : torch.Tensor, default=None
        Magnitude of the same shape; it sharpens the edge weights.
    mask : torch.Tensor, default=None
        Voxels to unwrap; the others are returned unchanged.
    return_reliability : bool, default=False
        Also return, per voxel, the weakest edge weight in ``[0, 1]`` on the
        path from the first seed: low where the voxel was reached only across
        noise or a phase change near a turn per voxel, so its whole turns are a
        guess; 0 in every component but the first seed's.

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        The unwrapped phase, of the input's shape and dtype, and with
        ``return_reliability`` the float32 reliability.

    Examples
    --------
    >>> import math, torch
    >>> from bartorch import tools
    >>> ramp = torch.linspace(0, 6 * math.pi, 32)[None].expand(32, 32)
    >>> wrapped = torch.angle(torch.exp(1j * ramp))
    >>> unwrapped = tools.romeo_unwrap(wrapped[None])  # (z, y, x)
    >>> round(float((unwrapped[0] - unwrapped[0, 0, 0] - ramp).abs().max()), 3)
    0.0
    """
    if phase.ndim != 3:
        raise ValueError(f"phase must be (z, y, x), got shape {tuple(phase.shape)}")
    for name, other in (("magnitude", magnitude), ("mask", mask)):
        if other is not None and tuple(other.shape) != tuple(phase.shape):
            raise ValueError(
                f"{name} shape {tuple(other.shape)} differs from phase {tuple(phase.shape)}"
            )
    device = phase.device
    return _romeo_tree(
        phase.float(),
        None if magnitude is None else magnitude.to(device).float(),
        None if mask is None else mask.to(device) != 0,
        return_reliability=return_reliability,
    )
