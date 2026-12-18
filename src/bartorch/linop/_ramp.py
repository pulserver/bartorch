"""EPI ramp-sampled readout resampling."""

from __future__ import annotations

from bartorch.linop._base import LinearOperator

__all__ = ["RampResampling"]


class RampResampling(LinearOperator):
    """Band-limited resampling from measured to target readout coordinates.

    Coordinates are in cycles per image pixel; support is the image extent
    in pixels. The matrix has shape (targets, samples).

    Parameters
    ----------
    sample_positions : array_like
        Measured readout coordinates in cycles per pixel.
    target_positions : array_like
        Target readout coordinates in cycles per pixel.
    support : int
        Image extent in pixels.
    delay : float, default=0.0
        Readout delay in samples.
    regularization : float, default=1e-6
        Relative regularization of the resampling solve.

    Examples
    --------
    >>> import torch
    >>> from bartorch.linop import RampResampling
    >>> measured = torch.sin(torch.linspace(-1.4, 1.4, 96)) * 0.5
    >>> uniform = torch.arange(-32.0, 32.0) / 64
    >>> RampResampling(measured, uniform, 64).matrix.shape
    torch.Size([64, 96])
    """

    def __init__(
        self, sample_positions, target_positions, support, *, delay=0.0, regularization=1e-6
    ):
        from bartorch.tools._correct._epi import epi_ramp_operator

        self.matrix = epi_ramp_operator(
            sample_positions,
            target_positions,
            support,
            delay=delay,
            regularization=regularization,
        )
        self.ishape = (self.matrix.shape[1],)
        self.oshape = (self.matrix.shape[0],)
        super().__init__()

    def forward(self, x, out=None):  # noqa: D102
        value = self.apply_readouts(x)
        return value if out is None else out.copy_(value)

    def adjoint(self, y, out=None):  # noqa: D102
        value = y @ self.matrix.conj().to(device=y.device, dtype=y.dtype)
        return value if out is None else out.copy_(value)

    def apply_readouts(self, data):
        """Apply to arbitrary leading coil or batch axes.

        Parameters
        ----------
        data : torch.Tensor
            Readouts with samples along the last axis.

        Returns
        -------
        torch.Tensor
            Resampled readouts.
        """
        return data @ self.matrix.T.to(device=data.device, dtype=data.dtype)
