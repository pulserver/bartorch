"""Image-based calibration of Wave trajectories from the first temporal coefficient."""

from __future__ import annotations

import math

import torch
from torch.nn.functional import pad


def _response(k, scale, delay):
    """Shift the sampled curve, continuing the two end segments outside the ADC."""
    t = torch.arange(k.shape[-1], device=k.device) - delay[..., None]
    left = t.floor().long().clamp_(0, k.shape[-1] - 2)
    a, b = k.expand_as(t).gather(-1, left), k.expand_as(t).gather(-1, left + 1)
    return scale[..., None] * torch.lerp(a, b, t - left)


def _minimize(cost, k):
    """Bounded two-parameter Nelder-Mead. Batch both axes and trial points on device."""
    p = k.new_tensor([[0, 0], [0.25, 0], [0, 0.25]]).expand(len(k), -1, -1)
    bounds = k.new_tensor([8, 6])
    values = cost(p)
    initial = values[:, 0]
    for step in range(150):
        values, idx = values.sort(dim=1, stable=True)
        p = p.gather(1, idx[..., None].expand_as(p))
        best, middle, worst = p.unbind(1)
        done = ((p - best[:, None]).abs().amax(dim=(1, 2)) <= 2e-5) & (
            values[:, -1] - values[:, 0] <= 2e-6
        )
        if step % 8 == 0 and bool(done.all()):
            break
        center = (best + middle) / 2
        diff = center - worst
        # A fixed batch avoids a host decision for each reflection or contraction.
        candidates = torch.stack(
            [
                center + diff,
                center + 2 * diff,
                center + diff / 2,
                center - diff / 2,
                center,
                (best + worst) / 2,
            ],
            dim=1,
        ).clamp(-bounds, bounds)
        scores = cost(candidates)
        r, e, outer, inner = scores[:, :4].unbind(1)
        lo, mid, hi = values.unbind(1)
        shrink = (r >= mid) & torch.where(r < hi, outer > r, inner >= hi)
        pick = torch.where(r < mid, ((r < lo) & (e < r)).long(), torch.where(r < hi, 2, 3))
        pick = torch.where(shrink, 5, pick)
        new = candidates.gather(1, pick[:, None, None].expand(-1, 1, 2)).squeeze(1)
        new_cost = scores.gather(1, pick[:, None]).squeeze(1)
        update = torch.stack((best, torch.where(shrink[:, None], center, middle), new), 1)
        next_values = torch.stack((lo, torch.where(shrink, scores[:, 4], mid), new_cost), 1)
        p = torch.where(done[:, None, None], p, update)
        values = torch.where(done[:, None], values, next_values)
    else:
        raise RuntimeError("Wave calibration did not converge")
    if bool((best.abs() >= bounds - 2e-5).any()):
        raise RuntimeError("Wave calibration reached a gain or delay bound")
    if not bool(torch.isfinite(values).all()):
        raise RuntimeError("Nonfinite Wave calibration cost")
    return best, torch.stack((initial, values[:, 0]), dim=1)


def _planes(image, support, fov, readout_offset, n):
    """Restrict the edge objective to supported pixels on the orthogonal planes."""
    rows, masks, positions = [], [], []

    def section(v, axis):
        if v.ndim == 2:
            return v
        return v.select(1 - axis, v.shape[1 - axis] // 2)

    for axis, length in enumerate(fov[:-1]):
        plane = section(image, axis).to(torch.complex128)
        active = (plane != 0) if support is None else section(support, axis)
        plane = plane.masked_fill(~active, 0)
        norm = torch.linalg.vector_norm(plane)
        keep = (torch.linalg.vector_norm(plane, dim=-1) > 1e-6 * norm).nonzero().flatten()[::3]
        if len(keep) < 2 or not bool(torch.isfinite(norm)):
            raise ValueError("Need finite signal on multiple supported rows of each central plane")
        if not bool((plane[keep].diff(dim=-1).abs() > 0).any()):
            raise ValueError("Need readout structure for Wave calibration")
        rows.append(plane[keep] / norm)
        masks.append(active[keep])
        positions.append((keep - plane.shape[0] // 2).double() * (length / plane.shape[0]))

    longest = max(map(len, rows))

    def stack(items):
        return torch.stack([pad(v, (0, 0, 0, longest - len(v))) for v in items])

    x = stack(rows)
    coord = torch.stack([pad(v, (0, longest - len(v))) for v in positions])
    nx = image.shape[-1]
    dx = fov[-1] / nx
    ramp = (torch.arange(nx, device=x.device, dtype=torch.float64) - nx // 2) * dx
    start = n // 2 - nx // 2
    x = pad(x * torch.exp(-2j * math.pi * readout_offset * ramp), (start, n - nx - start))
    spec = torch.fft.fft(torch.fft.ifftshift(x, dim=-1), norm="ortho")
    return spec, coord, stack(masks), start


def estimate(image, k, fov, support, readout_offset, previous):
    """Fit gain in percentage points and delay in ADC samples on each phase axis."""
    if k.ndim != 2 or k.shape[0] != image.ndim - 1 or k.shape[1] < max(2, image.shape[-1]):
        raise ValueError("Expected (readout, encodes) with readout at least the image width")
    if not bool((torch.isfinite(k).all() & (k.std(dim=1) > 0).all())):
        raise ValueError("Each Wave trajectory must be finite and vary over the readout")
    if previous is None:
        scale = k.new_ones(len(k))
        delay = k.new_zeros(len(k))
        current = k
    else:
        scale, delay = previous
        current = _response(k, scale, delay)
    spec, coord, active, start = _planes(image, support, fov, readout_offset, k.shape[-1])
    end = start + image.shape[-1]

    def cost(p):
        gain, shift = p.unbind(-1)
        delta = _response(current[:, None], 1 + gain / 100, shift) - current[:, None]
        delta = torch.fft.ifftshift(delta - delta.mean(-1, keepdim=True), dim=-1)
        phase = torch.exp(2j * math.pi * coord[:, None, :, None] * delta[:, :, None, :])
        x = torch.fft.ifft(spec[:, None] * phase, norm="ortho")
        edges = (x - x.roll(1, -1)).abs().roll(k.shape[-1] // 2, -1)[..., start:end]
        return ((50 * edges).tanh() * active[:, None]).sum((-2, -1)) / 2

    p, scores = _minimize(cost, k)
    scale = scale * (1 + p[:, 0] / 100)
    delay = delay + p[:, 1]
    return scale, delay, _response(k, scale, delay), scores


def psf(k, shape, fov, centred, dtype):
    """Form the dense PSF once from per-axis phase factors, without a dense phase tensor."""
    if not centred:
        k = torch.fft.ifftshift(k, dim=-1)
    factors = []
    for axis, n in enumerate(shape[:-1]):
        r = (torch.arange(n, device=k.device, dtype=torch.float64) - n // 2) * (fov[axis] / n)
        factors.append(torch.exp(-2j * math.pi * r[:, None] * k[axis]).to(dtype))
    if len(factors) == 1:
        return factors[0]
    return factors[0][:, None, :] * factors[1][None, :, :]
