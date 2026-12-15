import torch


def _kspace(x, shape):
    import bartorch

    return bartorch.fft(x, (-1, -2), unitary=True).reshape(shape)


def test_a_margosian_fill_keeps_the_acquired_lines_and_the_constrained_image_elsewhere():
    from bartorch.apps._partial_fourier import _merge as partial_fourier_merge

    generator = torch.Generator().manual_seed(0)
    shape = (1, 16, 8)
    image, constrained = (
        torch.randn(shape, generator=generator, dtype=torch.complex64) for _ in range(2)
    )
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, 4:, :] = True
    filled = partial_fourier_merge(image, constrained, sampled)

    assert torch.allclose(_kspace(filled, shape)[:, 4:], _kspace(image, shape)[:, 4:], atol=1e-5)
    assert torch.allclose(
        _kspace(filled, shape)[:, :4], _kspace(constrained, shape)[:, :4], atol=1e-5
    )


def test_pocs_fills_a_partial_fourier_image_of_a_known_phase_and_keeps_its_acquired_lines():
    from bartorch.apps._partial_fourier import (
        _acquired as partial_fourier_acquired,
    )
    from bartorch.apps._partial_fourier import (
        _pocs as partial_fourier_pocs,
    )

    generator = torch.Generator().manual_seed(0)
    shape = (1, 32, 8)
    y = torch.linspace(-1, 1, 32).reshape(1, 32, 1)
    phase = torch.exp(1j * (2.0 * y + 0.5)).expand(shape).to(torch.complex64)
    truth = phase * (1 + torch.rand(shape, generator=generator)).to(torch.complex64)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, 8:, :] = True
    zero_filled = partial_fourier_acquired(truth, sampled)
    filled = partial_fourier_pocs(zero_filled, phase, sampled, maxiter=50)

    assert torch.allclose(
        _kspace(filled, shape)[:, 8:], _kspace(zero_filled, shape)[:, 8:], atol=1e-5
    )
    error = (filled - truth).norm() / truth.norm()
    assert error < 0.5 * (zero_filled - truth).norm() / truth.norm()
