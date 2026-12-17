"""``bartorch.apps`` against the applications they are assembled from.

An app is a re-expression of a BART application, so on a grid the test is
``torch.equal``: a difference in the last place would mean some step was done
twice, once by BART and once by this package.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest
import torch

import bartorch
import bartorch._reference as ref
import bartorch.tools as bt
from bartorch import _dispatch, _finufft, apps, linop, nlop, optim, priors
from bartorch.optim._linear import CG
from bartorch.optim._pocs import POCS


def _multi_echo(TE, shape, *, unknown=("T2",), bounds=None, **kwargs):  # noqa: N803
    """``BlochSignalModel`` over BlochSim's multi-echo decay, ``T2`` bounded to [1, 1000] ms."""
    from blochsim.simulators import MultiEchoSimulator

    bounds = {"T2": (1.0, 1000.0), **(bounds or {})}
    return nlop.BlochSignalModel(
        MultiEchoSimulator(TE=list(TE)),
        *unknown,
        shape=shape,
        bounds=bounds,
        contrasts=len(TE),
        **kwargs,
    )


def _inversion_recovery(TI, shape, **kwargs):  # noqa: N803
    """``BlochSignalModel`` over BlochSim's inversion recovery, ``T1`` bounded to [10, 5000] ms."""
    from blochsim.simulators import InversionRecoverySimulator

    return nlop.BlochSignalModel(
        InversionRecoverySimulator(TI=list(TI)),
        "T1",
        shape=shape,
        bounds={"T1": (10.0, 5000.0)},
        contrasts=len(TI),
        **kwargs,
    )


SIZE, COILS, ACCEL = 24, 4, 2


@pytest.fixture
def _whole_coil_operator():
    """``pics`` walks every coil at once; the package's default is a slab."""
    before = _dispatch.coil_batch()
    _dispatch.set_coil_batch(0)
    yield
    _dispatch.set_coil_batch(before)


def _cartesian():
    kspace = bt.phantom(SIZE, coils=COILS, kspace=True)
    maps = bt.ecalib(kspace, maps=1)
    mask = torch.zeros(SIZE, dtype=torch.complex64)
    mask[::ACCEL] = 1
    mask[SIZE // 2 - 2 : SIZE // 2 + 2] = 1
    return kspace * mask.reshape(SIZE, 1), maps


def _wavelet(**kwargs):
    return priors.Wavelet(axes=(-1, -2), weight=0.01, **kwargs)


def _tv(weight=0.01):
    return priors.TotalVariation(axes=(-1, -2), weight=weight)


def _llr():
    return priors.LocallyLowRank(axes=(-1, -2), weight=0.01, block=4)


def _tgv(weight=0.01):
    return priors.TotalGeneralizedVariation(axes=(-1, -2), weight=weight)


#: What the tool is given.  The app is given the same, which is the point: the
#: two take the same arguments and the app is the one without the command.
_CONFIGURATIONS = [
    ("plain", {}),
    ("tikhonov", {"l2": 0.1}),
    # `-R Q:` and `-r` name the same `L2IMG` term (grecon/optreg.c:386), and
    # conjugate gradients has no proximal step to apply it with, so the app
    # has to read one as the other.
    ("tikhonov as a term", {"regularizers": priors.L2(0.1)}),
    ("wavelet admm", {"regularizers": _wavelet(), "solver": "admm"}),
    ("wavelet fista", {"regularizers": _wavelet(), "solver": "fista"}),
    ("wavelet ist", {"regularizers": _wavelet(), "solver": "ist"}),
    ("no cycle spinning", {"regularizers": _wavelet(randshift=False), "solver": "fista"}),
    ("tv pridu", {"regularizers": _tv(), "solver": "pridu"}),
    ("tv admm", {"regularizers": _tv(0.005), "solver": "admm"}),
    ("locally low rank", {"regularizers": _llr(), "solver": "admm"}),
    ("two terms", {"regularizers": [_wavelet(), _tv(0.005)], "solver": "admm"}),
    ("tgv admm", {"regularizers": _tgv(), "solver": "admm"}),
    ("tgv pridu", {"regularizers": _tgv(), "solver": "pridu"}),
    # No solver named: the app chooses the one `italgo_choose` chooses.
    ("wavelet, chosen", {"regularizers": _wavelet()}),
    ("tv, chosen", {"regularizers": _tv()}),
    ("two terms, chosen", {"regularizers": [_wavelet(), _tv(0.005)]}),
]


#: The app's ``rescale`` and the command's ``-S``: the image in the data's
#: units, and the image of the scaled data.
_UNITS = [({}, {"rescale": True}), ({"rescale": False}, {})]


@pytest.mark.parametrize("ours_units,their_units", _UNITS, ids=["rescaled", "normalized"])
@pytest.mark.parametrize(
    "arguments", [a for _, a in _CONFIGURATIONS], ids=[n for n, _ in _CONFIGURATIONS]
)
def test_the_app_is_the_tool_to_the_last_bit(
    arguments, ours_units, their_units, _whole_coil_operator
):
    kspace, maps = _cartesian()
    tool = ref.pics(kspace, maps, maxiter=20, **arguments, **their_units).squeeze()
    ours = apps.pics(kspace, maps, maxiter=20, **arguments, **ours_units).squeeze()
    assert torch.equal(ours, tool), f"maximum difference {float((ours - tool).abs().max()):.3e}"


@pytest.mark.parametrize(
    "arguments",
    [
        {"l2": 0.01},
        {"regularizers": _wavelet(), "solver": "fista"},
        {"regularizers": _tv(0.005), "solver": "admm"},
    ],
    ids=["tikhonov", "wavelet fista", "tv admm"],
)
def test_two_sets_of_maps_give_the_tools_two_images_to_the_last_bit(
    arguments, _whole_coil_operator
):
    """``ecalib`` with two sets returns ``(sets, coils, z, y, x)``; the image
    carries the sets in front, ``(sets, y, x)``, as the command's does."""
    kspace, _ = _cartesian()
    maps = bt.ecalib(bt.phantom(SIZE, coils=COILS, kspace=True), maps=2)
    ours = apps.pics(kspace, maps, maxiter=20, **arguments)
    tool = ref.pics(kspace, maps, maxiter=20, rescale=True, **arguments)
    assert ours.shape == (2, SIZE, SIZE)
    assert torch.equal(ours, tool.reshape(ours.shape))


def test_off_the_grid_two_sets_of_maps_give_the_tools_two_images():
    traj, _, _ = _radial()
    kspace = bt.phantom(32, coils=4, kspace=True)
    maps = bt.ecalib(kspace, maps=2)
    encoding = linop.NoncartesianSense(maps.squeeze(2), (2, 32, 32), traj=traj)
    image = torch.zeros(2, 32, 32, dtype=torch.complex64)
    image[0] = torch.as_tensor(bt.phantom(32)).to(torch.complex64)
    measured = encoding(image)

    # Past about six iterations this solve amplifies round-off a thousandfold,
    # which a machine's own reduction order then decides.
    ours = apps.pics(measured, maps, traj=traj, l2=0.01, maxiter=5)
    tool = ref.pics(measured[..., None], maps, traj=traj, l2=0.01, maxiter=5, rescale=True)
    assert ours.shape == (2, 32, 32)
    torch.testing.assert_close(
        ours, tool.reshape(ours.shape), rtol=0, atol=1e-5 * float(ours.abs().max())
    )


def test_the_image_scales_with_the_kspace_and_the_normalized_image_does_not(
    _whole_coil_operator,
):
    """Two acquisitions of one object at different signal levels keep their
    ratio, which a quantitative series such as variable-flip-angle T1 mapping
    is read from; the normalized image divides it out."""
    kspace, maps = _cartesian()
    arguments = {"regularizers": _wavelet(), "solver": "fista", "maxiter": 20}
    image = apps.pics(kspace, maps, **arguments)
    brighter = apps.pics(3.0 * kspace, maps, **arguments)
    assert float((brighter - 3.0 * image).abs().max()) < 1e-5 * float(brighter.abs().max())

    normalized = apps.pics(kspace, maps, rescale=False, **arguments)
    assert float(
        (normalized - apps.pics(3.0 * kspace, maps, rescale=False, **arguments)).abs().max()
    ) < (1e-5 * float(normalized.abs().max()))
    assert not torch.allclose(image, normalized)


def test_a_given_scaling_is_what_the_image_is_multiplied_back_by(_whole_coil_operator):
    kspace, maps = _cartesian()
    normalized = apps.pics(kspace, maps, l2=0.1, maxiter=20, scaling=2048.0, rescale=False)
    image = apps.pics(kspace, maps, l2=0.1, maxiter=20, scaling=2048.0)
    assert torch.equal(image, normalized * 2048.0)


def test_the_iteration_is_the_one_the_terms_choose():
    """``italgo_choose`` (grecon/italgo.c), written out: an l2 penalty on the
    image leaves the choice where it was, the total variations take ADMM, and
    anything else takes FISTA first and ADMM after."""
    from bartorch.apps._pics import _chosen

    assert _chosen([]) == "cg"
    assert _chosen([priors.L2(0.01)]) == "cg"
    assert _chosen([_wavelet()]) == "fista"
    assert _chosen([_tv()]) == "admm"
    assert _chosen([_wavelet(), _tv()]) == "admm"
    assert _chosen([_tv(), _wavelet()]) == "admm"


def test_niht_is_refused_by_name():
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="hard thresholding.*not supported"):
        apps.pics(kspace, maps, solver="niht", maxiter=1)


def test_an_l2_term_is_the_weight_once(_whole_coil_operator):
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="given once"):
        apps.pics(kspace, maps, regularizers=priors.L2(0.1), l2=0.2)
    with pytest.raises(ValueError, match="not several"):
        apps.pics(kspace, maps, regularizers=[priors.L2(0.1), priors.L2(0.2)])


@pytest.mark.parametrize(
    "term", [priors.FourierL1((-1, -2), 0.01), priors.Laplace((-1, -2), 0.01)], ids=repr
)
def test_a_first_term_over_a_transform_is_not_thresholded_on_the_image(term, _whole_coil_operator):
    """The application chooses FISTA for these and hands it no transform
    (``trafos_cond`` in pics.c), so the tool thresholds the image itself.  The
    app refuses that choice and takes the term under ADMM, which applies it."""
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="solver='admm'"):
        apps.pics(kspace, maps, regularizers=term)
    tool = ref.pics(
        kspace, maps, maxiter=20, regularizers=term, solver="admm", rescale=True
    ).squeeze()
    ours = apps.pics(kspace, maps, maxiter=20, regularizers=term, solver="admm").squeeze()
    assert torch.equal(ours, tool)


def test_an_unknown_solver_is_refused():
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="solver must be one of"):
        apps.pics(kspace, maps, solver="newton")


@pytest.mark.parametrize("ours_units,their_units", _UNITS, ids=["rescaled", "normalized"])
@pytest.mark.parametrize("solver", ["cg", "ist", "fista", "admm"])
def test_a_warm_start_reaches_the_iteration(solver, ours_units, their_units, _whole_coil_operator):
    """And moves the answer, so the equality is not two cold starts agreeing.

    ``pics -W`` divides the warm start by the scaling only under ``-S``, where
    the answer is put back into the data's units at the end (pics.c:627).  A
    start is in the units of the answer either way, and so the app takes one.
    """
    kspace, maps = _cartesian()
    arguments = {} if solver == "cg" else {"regularizers": _wavelet(), "solver": solver}
    warm = 0.5 * apps.pics(kspace, maps, maxiter=5, **ours_units)

    tool = ref.pics(kspace, maps, maxiter=20, warm_start=warm, **arguments, **their_units).squeeze()
    ours = apps.pics(kspace, maps, maxiter=20, initial=warm, **arguments, **ours_units).squeeze()
    cold = ref.pics(kspace, maps, maxiter=20, **arguments, **their_units).squeeze()

    assert torch.equal(ours, tool)
    assert not torch.equal(tool, cold), "the warm start changed nothing, so this proves nothing"


def test_the_eigenvalue_step_is_the_tools():
    """``pics -e`` is ``eigen ? 30 : 0`` power iterations (pics.c:667).

    Held to round-off rather than to the bits: the starting vector comes from
    BART's process-global generator, so the tool's call and the app's do not
    start it from the same place.
    """
    kspace, maps = _cartesian()
    arguments = {"regularizers": _wavelet(), "solver": "fista"}
    tool = ref.pics(kspace, maps, maxiter=20, eigen_step=True, rescale=True, **arguments).squeeze()
    ours = apps.pics(kspace, maps, maxiter=20, eigen_step=True, **arguments).squeeze()
    plain = apps.pics(kspace, maps, maxiter=20, **arguments).squeeze()

    assert float((ours - tool).abs().max()) < 1e-5 * float(tool.abs().max())
    assert not torch.equal(ours, plain), "the eigenvalue step changed nothing"


def test_conjugate_gradients_takes_no_eigenvalue_step():
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="cg does not take"):
        apps.pics(kspace, maps, eigen_step=True)


def _radial(size=32, coils=4, spokes=32):
    sens = bt.coils(grid=bt.grid(size=(size, size, 1)), first_channels=coils)[:, 0]
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    traj = bt.traj(readout=size, spokes=spokes, radial=True, golden=True)
    encoding = linop.NoncartesianSense(sens, (size, size), traj=traj)
    image = torch.as_tensor(bt.phantom(size)).to(torch.complex64)
    return traj, sens[:, None], bt.noise(encoding(image), variance=1e-6, seed=7)


def _radial_frames(size=24, coils=4, frames=4, spokes=8):
    sens = bt.coils(grid=bt.grid(size=(size, size, 1)), first_channels=coils)[:, 0]
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    traj = bt.traj(readout=size, spokes=frames * spokes, radial=True, golden=True)
    return sens, traj.reshape(frames, spokes, *traj.shape[-2:])


def test_off_the_grid_the_image_carries_the_trajectory_frames():
    sens, traj = _radial_frames()
    frames, size = traj.shape[0], sens.shape[-1]
    encoding = linop.NoncartesianSense(sens, (frames, size, size), traj=traj)
    image = torch.as_tensor(bt.phantom(size)).to(torch.complex64).expand(frames, size, size)
    kspace = encoding(image.contiguous())
    assert apps.pics(kspace, sens[:, None], traj=traj, l2=0.01, maxiter=5).shape == (
        frames,
        size,
        size,
    )


def test_off_the_grid_a_basis_puts_its_coefficients_on_the_frame_axis():
    """The image of a subspace reconstruction is ``(coeffs, y, x)``, and the
    app solves the problem the operator built by hand states."""
    sens, traj = _radial_frames()
    frames, size, coeffs = traj.shape[0], sens.shape[-1], 2
    basis = torch.stack([torch.ones(frames), torch.linspace(-1.0, 1.0, frames)]).to(torch.complex64)
    A = linop.NoncartesianSense(sens, (coeffs, size, size), traj=traj, basis=basis)
    truth = torch.zeros(coeffs, size, size, dtype=torch.complex64)
    truth[0] = torch.as_tensor(bt.phantom(size)).to(torch.complex64)
    kspace = A(truth)

    # Past about six iterations this solve amplifies round-off a thousandfold,
    # which a machine's own reduction order then decides.
    image = apps.pics(kspace, sens[:, None], traj=traj, basis=basis, l2=0.001, maxiter=5)

    scale = optim.data_scaling(kspace[..., None], A=A) or 1.0
    expected = optim.cg(kspace * (1.0 / scale), A, 0.001, maxiter=5) * scale
    assert image.shape == (coeffs, size, size)
    torch.testing.assert_close(image, expected, rtol=1e-4, atol=1e-5 * float(expected.abs().max()))


def test_off_the_grid_the_app_is_the_tool_to_round_off():
    """Not the bits, and they cannot be: a non-uniform transform spread over
    threads sums in the order the threads finish in, so nothing off the grid is
    bit-reproducible.  ``pics`` is not reproducible against itself there --
    twice over the same data it differs by about 6e-07 of the peak, the same
    size as the difference asserted here -- so an equality would be a statement
    about the thread count rather than about the pipeline.
    """
    traj, maps, measured = _radial()
    term = _tv(0.001)
    tool = ref.pics(
        measured[..., None],
        maps,
        traj=traj,
        regularizers=term,
        solver="admm",
        maxiter=10,
        rescale=True,
    ).squeeze()
    ours = apps.pics(
        measured, maps, traj=traj, regularizers=term, solver="admm", maxiter=10
    ).squeeze()
    assert float((ours - tool).abs().max()) < 1e-5 * float(tool.abs().max())


def test_off_the_grid_weights_weight_the_data_term_as_the_tools_do():
    """``pics -p`` hands its weights to the transform, so the data term is
    ``|W (A x - y)|^2``: the weights are a diagonal of the encoding and not only
    of the data.  The square root of the Pipe-Menon density is the weighting that
    preconditions a radial solve."""
    traj, maps, measured = _radial()
    points = traj.real[..., :2].reshape(-1, 2)
    weights = bartorch.estimate_density(points, (32, 32)).sqrt().reshape(traj.shape[:-1])
    term = _tv(0.001)
    tool = ref.pics(
        measured[..., None],
        maps,
        traj=traj,
        pattern=weights[..., None],
        regularizers=term,
        solver="admm",
        maxiter=10,
        rescale=True,
    ).squeeze()
    ours = apps.pics(
        measured, maps, traj=traj, pattern=weights, regularizers=term, solver="admm", maxiter=10
    ).squeeze()
    unweighted = apps.pics(
        measured, maps, traj=traj, regularizers=term, solver="admm", maxiter=10
    ).squeeze()
    assert float((ours - tool).abs().max()) < 1e-5 * float(tool.abs().max())
    assert float((ours - unweighted).abs().max()) > 1e-3 * float(tool.abs().max())


# --- mobafit ---------------------------------------------------------------
#
# The model the app fits is BlochSim's rather than BART's, so there is nothing
# to be equal to; what a fit has to answer for is the relaxation time the data
# was made from, and the decay and the recovery are written out here.

FIT_SIZE = 12
ECHO_TIMES = [12.5 * (echo + 1) for echo in range(8)]
INVERSION_TIMES = [50.0, 150.0, 400.0, 900.0, 1500.0, 2500.0, 4000.0]


def _two_halves(left: float, right: float, size: int = FIT_SIZE) -> torch.Tensor:
    """A map of two constant halves, so one fit answers two relaxation times."""
    values = torch.full((size, size), left)
    values[:, size // 2 :] = right
    return values


def test_a_decay_is_fitted_to_the_time_it_was_made_from():
    """``M0 exp(-TE / T2)``, written out here and recovered from the images."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    images = torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2).to(torch.complex64)

    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))
    fitted = apps.mobafit(images, model, T2=80.0)["T2"]

    assert torch.allclose(fitted, t2, rtol=1e-3)


def test_a_recovery_is_fitted_to_the_time_it_was_made_from():
    from bartorch import nlop

    model = _inversion_recovery(INVERSION_TIMES, (FIT_SIZE, FIT_SIZE))
    left = model(model.initial(T1=800.0))
    right = model(model.initial(T1=1400.0))
    images = torch.cat([left[..., : FIT_SIZE // 2], right[..., FIT_SIZE // 2 :]], dim=-1)

    fitted = apps.mobafit(images, model, T1=1000.0)["T1"]

    assert torch.allclose(fitted, _two_halves(800.0, 1400.0), rtol=1e-3)


def test_the_magnitude_is_fitted_where_the_phase_is_thrown_away():
    """``mobafit -a``: a decay whose phase varies across the image, given to
    the fit as a magnitude, is the same T2 as the decay itself."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    phase = torch.exp(1j * torch.linspace(-1.0, 1.0, FIT_SIZE))[None, :]
    images = (torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2) * phase).abs()

    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))
    fitted = apps.mobafit(images.to(torch.complex64), model, magnitude=True, T2=80.0)["T2"]

    assert torch.allclose(fitted, t2, rtol=1e-3)


def test_a_magnitude_fit_discards_the_phase_of_complex_data():
    """``mobafit -a`` takes the modulus of the data as well as of the model, so
    a phased complex decay fits its T2 and the modulus of its amplitude."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    phase = torch.exp(1j * torch.linspace(-1.0, 1.0, FIT_SIZE))[None, :]
    images = 2.0 * torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2) * phase

    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))
    fitted = apps.mobafit(images.to(torch.complex64), model, magnitude=True, T2=80.0)

    assert torch.allclose(fitted["T2"], t2, rtol=1e-3)
    assert torch.allclose(fitted["amplitude"].abs(), torch.full_like(t2, 2.0), rtol=1e-3)


def test_a_voxel_with_no_signal_keeps_the_value_it_started_from():
    """``mobafit`` skips a patch whose data is zero; an unconstrained voxel
    would otherwise walk wherever the bounds allow."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    images = torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2).to(torch.complex64)
    images[:, 0] = 0.0

    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))
    fitted = apps.mobafit(images, model, T2=80.0)["T2"]

    assert torch.allclose(fitted[0], torch.full((FIT_SIZE,), 80.0), atol=1e-3)
    assert torch.allclose(fitted[1:], t2[1:], rtol=1e-3)


def test_mobafit_answers_the_same_decay_whatever_units_the_images_are_in():
    """Images in a scanner's arbitrary units fit to the T2 of the same images
    at unit peak, and the amplitude comes back in the units it went in."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    images = torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2).to(torch.complex64)
    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))

    unit = apps.mobafit(images, model, T2=80.0)
    for scale in (1e3, 1e-3):
        scaled = apps.mobafit(images * scale, model, T2=80.0)
        torch.testing.assert_close(scaled["T2"], unit["T2"], rtol=1e-4, atol=0.0)
        torch.testing.assert_close(
            scaled["amplitude"] / scale, unit["amplitude"], rtol=1e-4, atol=1e-6
        )
        torch.testing.assert_close(scaled["T2"], t2, rtol=1e-3, atol=0.0)


def test_an_amplitude_given_in_the_images_units_starts_the_fit_where_it_would_at_unit_peak():
    """A start of 1000 on images at a peak of 1000 is a start of one on the
    same images at unit peak, so even one step lands in the same place."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    images = torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2).to(torch.complex64)
    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))

    unit = apps.mobafit(images, model, iterations=1, T2=40.0, amplitude=1.0)
    scaled = apps.mobafit(1e3 * images, model, iterations=1, T2=40.0, amplitude=1e3)

    torch.testing.assert_close(scaled["T2"], unit["T2"], rtol=1e-4, atol=0.0)
    torch.testing.assert_close(scaled["amplitude"], 1e3 * unit["amplitude"], rtol=1e-4, atol=1e-3)


def test_the_fit_is_taken_from_where_it_is_started():
    """The starting maps reach the loop: a fit stopped after one step is still
    near where it began, and a different beginning is a different answer."""
    from bartorch import nlop

    t2 = _two_halves(60.0, 110.0)
    images = torch.exp(-torch.tensor(ECHO_TIMES)[:, None, None] / t2).to(torch.complex64)
    model = _multi_echo(ECHO_TIMES, (FIT_SIZE, FIT_SIZE))

    one = apps.mobafit(images, model, iterations=1, T2=40.0)["T2"]
    other = apps.mobafit(images, model, iterations=1, T2=200.0)["T2"]

    assert float((one - other).abs().max()) > 1.0
    assert float(one.median()) < float(other.median())


def test_mobafit_finds_what_scipy_finds():
    """Per voxel, the least-squares minimum scipy's trust-region solver reaches
    from the same start over the same bounded variables."""
    import numpy as np
    from scipy.optimize import least_squares

    from bartorch import nlop

    generator = torch.Generator().manual_seed(0)
    t2 = 30.0 + 200.0 * torch.rand(6, generator=generator)
    times = torch.tensor(ECHO_TIMES)
    clean = 1.5 * torch.exp(-times[:, None] / t2)
    images = (clean + 0.01 * torch.randn(clean.shape, generator=generator)).to(torch.complex64)
    model = _multi_echo(ECHO_TIMES, (6,))

    fitted = apps.mobafit(images, model, T2=80.0)["T2"]

    inner = model.model
    start = model.initial(T2=80.0).real.movedim(0, -1)
    data = images.mT / float(images.abs().max())
    for voxel in range(6):

        def residual(z, voxel=voxel):
            x = torch.as_tensor(z, dtype=torch.float32)[None]
            r = inner.A(x)[0] - data[voxel]
            return torch.cat((r.real, r.imag)).double().numpy()

        found = least_squares(residual, start[voxel].double().numpy(), diff_step=1e-3)
        theirs = inner.split(torch.as_tensor(found.x, dtype=torch.float32)[None])["T2"]
        np.testing.assert_allclose(float(fitted[voxel]), float(theirs[0]), rtol=1e-3)


# --- moba ------------------------------------------------------------------
#
# The same decay as above, now behind coils and an FFT: the echo images are
# written out, the sensitivities are smooth analytic profiles, the k-space is
# torch's own centred unitary FFT of their product, and each echo keeps its own
# random half of the phase encodes.  What the fit answers for is the T2 the
# images were made from.

MOBA_SIZE, MOBA_COILS, MOBA_ECHOES = 16, 4, 6
MOBA_ECHO_TIMES = [12.5 * (echo + 1) for echo in range(MOBA_ECHOES)]
#: Fewer steps than the app's default, which is enough for a noiseless phantom
#: and keeps each fit to a few seconds.
MOBA_SETTINGS = {"iterations": 12, "cg_maxiter": 20}


def _moba_phantom(size: int = MOBA_SIZE):
    """Echo images of a disc of two T2 halves, smooth coils, and the support."""
    y, x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size), torch.linspace(-1.0, 1.0, size), indexing="ij"
    )
    support = x**2 + y**2 < 0.8
    t2 = _two_halves(60.0, 110.0, size)
    amplitude = torch.where(support, 1.0, 0.0) * torch.exp(0.5j * x)
    te = torch.tensor(MOBA_ECHO_TIMES)[:, None, None]
    images = (amplitude * torch.exp(-te / t2)).to(torch.complex64)
    angles = torch.arange(MOBA_COILS) * (2 * torch.pi / MOBA_COILS)
    coils = torch.stack(
        [
            torch.exp(-((x - 1.5 * torch.cos(a)) ** 2 + (y - 1.5 * torch.sin(a)) ** 2) / 18.0)
            * torch.exp(1j * a)
            for a in angles
        ]
    ).to(torch.complex64)
    return images, coils, t2, support, amplitude


def _moba_kspace(images, coils):
    """``(echoes, coils, y, x)``: a random half of the lines per echo, and the centre."""
    coil_images = images[:, None] * coils[None]
    kspace = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(coil_images, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )
    size = images.shape[-1]
    generator = torch.Generator().manual_seed(0)
    lines = torch.zeros(MOBA_ECHOES, 1, size, 1)
    for echo in range(MOBA_ECHOES):
        lines[echo, 0, torch.randperm(size, generator=generator)[: size // 2]] = 1.0
        lines[echo, 0, size // 2 - 3 : size // 2 + 3] = 1.0
    return kspace * lines


def _relative(fitted, reference, support):
    return (fitted - reference)[support].abs() / reference[support]


def test_moba_fits_the_decay_behind_known_coils(device):
    from bartorch import nlop

    images, coils, t2, support, _ = _moba_phantom()
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    kspace = _moba_kspace(images, coils).to(device)

    fitted = apps.moba(kspace, model, coils.to(device), **MOBA_SETTINGS, T2=80.0)

    assert fitted["T2"].device.type == device
    error = _relative(fitted["T2"].cpu(), t2, support)
    assert float(error.median()) < 0.02
    assert float(error.max()) < 0.08


def test_moba_estimates_the_coils_with_the_decay(device):
    """Without sensitivities the coils are a second unknown; the T2 is still the
    one the images were made from, and the product of the fitted amplitude and
    coils -- which the data does fix, unlike either factor -- is the one the
    k-space was made from."""
    from bartorch import nlop

    images, coils, t2, support, amplitude = _moba_phantom()
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    kspace = _moba_kspace(images, coils).to(device)

    fitted = apps.moba(kspace, model, return_sensitivities=True, **MOBA_SETTINGS, T2=80.0)
    estimated = fitted.pop("sensitivities")
    assert estimated.device.type == device
    fitted, estimated = {name: m.cpu() for name, m in fitted.items()}, estimated.cpu()

    error = _relative(fitted["T2"], t2, support)
    assert float(error.median()) < 0.03
    assert float(error.max()) < 0.08
    assert estimated.shape == coils.shape
    product = (fitted["amplitude"] * estimated)[:, support]
    truth = (amplitude * coils)[:, support]
    assert float((product - truth).norm() / truth.norm()) < 0.15


def test_moba_fits_a_model_without_an_amplitude_to_unscaled_data():
    """Only an amplitude can absorb a scaling of the data, so a model without
    one is fitted to the k-space as it stands: unit-amplitude echoes fit the
    T2 they were made from."""
    from bartorch import nlop

    _, coils, t2, _, _ = _moba_phantom()
    te = torch.tensor(MOBA_ECHO_TIMES)[:, None, None]
    images = torch.exp(-te / t2).to(torch.complex64)
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE), amplitude=False)

    fitted = apps.moba(_moba_kspace(images, coils), model, coils, **MOBA_SETTINGS, T2=80.0)

    assert list(fitted) == ["T2"]
    assert float(((fitted["T2"] - t2).abs() / t2).max()) < 0.01


def test_moba_estimating_the_coils_adds_them_to_the_maps_only_when_asked():
    from bartorch import nlop

    images, coils, *_ = _moba_phantom()
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    kspace = _moba_kspace(images, coils)

    alone = apps.moba(kspace, model, **MOBA_SETTINGS, T2=80.0)
    with_coils = apps.moba(kspace, model, return_sensitivities=True, **MOBA_SETTINGS, T2=80.0)

    assert "sensitivities" not in alone
    assert set(with_coils) == {*alone, "sensitivities"}
    for name, value in alone.items():
        assert torch.equal(with_coils[name], value)


def test_moba_regularizes_towards_the_start_unless_given_a_reference():
    from bartorch import nlop

    images, coils, *_ = _moba_phantom()
    kspace = _moba_kspace(images, coils)
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))

    default = apps.moba(kspace, model, coils, **MOBA_SETTINGS, T2=80.0)
    stated = apps.moba(kspace, model, coils, **MOBA_SETTINGS, T2=80.0, reference={"T2": 80.0})

    for name, value in default.items():
        assert torch.equal(stated[name], value)


@pytest.mark.parametrize("sensitivities", [True, False], ids=["given", "estimated"])
def test_a_heavily_weighted_reference_pulls_the_decay_towards_it(sensitivities):
    """With a weight that does not decay, the fit is drawn to the reference.

    A reference of no decay at all -- an R2 of zero, a T2 past the upper bound,
    clamped inside it -- draws every voxel above the T2 a reference of a fast
    decay draws it to, and above the start.
    """
    from bartorch import nlop

    images, coils, _, support, _ = _moba_phantom()
    kspace = _moba_kspace(images, coils)
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    settings = {**MOBA_SETTINGS, "alpha": 1e3, "alpha_min": 1e3, "redu": 1.0, "T2": 80.0}
    given = (coils,) if sensitivities else ()

    slow = apps.moba(kspace, model, *given, **settings, reference={"T2": float("inf")})
    fast = apps.moba(kspace, model, *given, **settings, reference={"T2": 20.0})

    assert bool((slow["T2"][support] > fast["T2"][support]).all())
    assert bool((slow["T2"][support] > 80.0).all())
    assert bool((fast["T2"][support] < 80.0).all())


def test_moba_refuses_kspace_that_is_not_the_encodings_samples():
    from bartorch import nlop

    images, coils, *_ = _moba_phantom()
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    with pytest.raises(ValueError, match=r"kspace is \(contrasts, coils, \*samples\)"):
        apps.moba(_moba_kspace(images, coils)[..., : MOBA_SIZE // 2], model, coils)


def test_moba_does_not_depend_on_the_scale_of_the_data():
    """The data is scaled before the solve and the amplitude after it, so a
    k-space a thousand times larger fits the same T2 and a thousand times the
    amplitude."""
    from bartorch import nlop

    images, coils, _, support, _ = _moba_phantom()
    kspace = _moba_kspace(images, coils)
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))

    one = apps.moba(kspace, model, coils, **MOBA_SETTINGS, T2=80.0)
    other = apps.moba(1000.0 * kspace, model, coils, **MOBA_SETTINGS, T2=80.0)

    assert torch.allclose(other["T2"][support], one["T2"][support], rtol=1e-3)
    assert torch.allclose(
        other["amplitude"][support], 1000.0 * one["amplitude"][support], rtol=1e-3
    )


def test_moba_fits_the_decay_along_a_trajectory_of_its_own_per_echo():
    """Radial spokes, a different set per echo, through the encoding the app
    fits with; the known quantity is still the T2."""
    from bartorch import nlop

    size, spokes = 12, 8
    images, coils, t2, support, _ = _moba_phantom(size)
    traj = bt.traj(readout=2 * size, spokes=spokes * MOBA_ECHOES, radial=True, golden=True)
    traj = traj.reshape(MOBA_ECHOES, spokes, *traj.shape[-2:])
    encoding = linop.NoncartesianSense(coils, (MOBA_ECHOES, size, size), traj=traj)
    # The encoding puts a contrast axis the trajectory indexes behind the
    # coils; the app takes the contrasts first.
    kspace = encoding(images).transpose(0, 1)

    model = _multi_echo(MOBA_ECHO_TIMES, (size, size))
    fitted = apps.moba(kspace, model, coils, traj=traj, **MOBA_SETTINGS, T2=80.0)

    error = _relative(fitted["T2"], t2, support)
    assert float(error.median()) < 0.02
    assert float(error.max()) < 0.1


@pytest.mark.parametrize("coils", [2, 3])
@pytest.mark.parametrize("per_contrast", [False, True], ids=["shared", "per-contrast"])
def test_moba_lays_the_data_out_as_its_encoding_whatever_the_coil_and_contrast_counts(
    coils, per_contrast
):
    """Each contrast encoded on its own is the data the app's encoding must
    predict, with a trajectory shared by the contrasts or one per contrast, also
    when there are as many coils as contrasts and the two layouts have the same
    shape."""
    from types import SimpleNamespace

    from bartorch.apps._moba import _given

    size, contrasts = 8, 2
    maps = torch.stack([(c + 1) * torch.ones(size, size) for c in range(coils)])
    maps = maps.to(torch.complex64)
    traj = torch.zeros(contrasts, 2, 4, 2)
    traj[0, :, :, 0] = torch.linspace(-2, 2, 4)
    traj[1, :, :, 1] = torch.linspace(-2, 2, 4)
    if not per_contrast:
        traj = traj[0]
    images = torch.stack([(2 * c + 1) * torch.ones(size, size) for c in range(contrasts)])
    images = images.to(torch.complex64)
    kspace = torch.stack(
        [
            linop.NoncartesianSense(maps, (size, size), traj=traj[c] if per_contrast else traj)(
                images[c]
            )
            for c in range(contrasts)
        ]
    )

    model = SimpleNamespace(voxels=(size, size), contrasts=contrasts)
    A, data = _given(kspace, maps, model, traj, None)
    predicted = A(images)

    assert float((predicted - data).norm() / predicted.norm()) < 1e-6
    expected = kspace.transpose(0, 1) if per_contrast else kspace
    assert torch.equal(data, expected.contiguous())


def test_moba_fits_the_decay_along_a_trajectory_per_echo_with_as_many_coils_as_echoes():
    """Four coils and four echoes, each echo on spokes of its own: the fit
    still finds the T2 the echoes were made from."""
    size, spokes, echoes = 12, 12, MOBA_COILS
    images, coils, t2, support, _ = _moba_phantom(size)
    images = images[:echoes]
    traj = bt.traj(readout=2 * size, spokes=spokes * echoes, radial=True, golden=True)
    traj = traj.reshape(echoes, spokes, *traj.shape[-2:])
    kspace = torch.stack(
        [
            linop.NoncartesianSense(coils, (size, size), traj=traj[e])(images[e])
            for e in range(echoes)
        ]
    )

    model = _multi_echo(MOBA_ECHO_TIMES[:echoes], (size, size))
    fitted = apps.moba(kspace, model, coils, traj=traj, **MOBA_SETTINGS, T2=80.0)

    error = _relative(fitted["T2"], t2, support)
    assert float(error.median()) < 0.02
    assert float(error.max()) < 0.1


@pytest.mark.parametrize(
    "arguments, match",
    [
        (["sensitivities", "return_sensitivities"], "estimated sensitivities"),
        (["traj"], "off the grid"),
        (["inner"], "whole state"),
    ],
)
def test_moba_refuses_what_it_cannot_estimate(arguments, match):
    from bartorch import nlop, optim

    images, coils, *_ = _moba_phantom()
    model = _multi_echo(MOBA_ECHO_TIMES, (MOBA_SIZE, MOBA_SIZE))
    given = {
        "sensitivities": coils,
        "return_sensitivities": True,
        "traj": bt.traj(readout=MOBA_SIZE, spokes=4),
        "inner": CG(),
    }
    with pytest.raises(ValueError, match=match):
        apps.moba(_moba_kspace(images, coils), model, **{name: given[name] for name in arguments})


# --- pocsense --------------------------------------------------------------


def _centred(x: torch.Tensor, axes: tuple[int, ...], inverse: bool = False) -> torch.Tensor:
    """numpy's centred unitary transform, which is what the app's samples are in."""
    shifted = torch.fft.ifftshift(x, dim=axes)
    moved = (torch.fft.ifftn if inverse else torch.fft.fftn)(shifted, dim=axes, norm="ortho")
    return torch.fft.fftshift(moved, dim=axes)


def _range(samples: torch.Tensor, maps: torch.Tensor, axes: tuple[int, ...]) -> torch.Tensor:
    """``E E^H`` written out with torch: combine the coils and spread them again."""
    image = (maps.conj() * _centred(samples, axes, inverse=True)).sum(0, keepdim=True)
    return _centred(maps * image, axes)


def _in_range(shape: int | list[int]):
    """Coil samples ``E x`` of a phantom, fully sampled, and the maps they were made with."""
    kspace = bt.phantom(shape, coils=COILS, kspace=True)
    maps = bt.ecalib(kspace, maps=1)
    axes = tuple(axis for axis in range(-kspace.ndim + 1, 0) if kspace.shape[axis] > 1)
    return _range(kspace, maps, axes), maps, axes


@pytest.mark.parametrize("shape", [SIZE, [16, 16, 16]], ids=["plane", "volume"])
def test_samples_the_coils_could_have_made_are_a_fixed_point(shape):
    """Every sample measured and every sample in the range of the maps: both
    projections leave it where it is."""
    samples, maps, _ = _in_range(shape)
    made = apps.pocsense(samples, maps, maxiter=5)
    scale = float(samples.abs().max())
    assert float((made - samples).abs().max()) / scale < 1e-4


@pytest.mark.parametrize(
    "arguments",
    [{}, {"alpha": 0.1}, {"robust": 0.05}, {"maxiter": 1}],
    ids=["plain", "l2", "robust", "one sweep"],
)
def test_the_answer_lies_in_the_range_of_the_coils(arguments):
    """Without a sparsity projection the last one in a sweep is onto the
    coils, or a scaling of it, so the answer is its own projection."""
    kspace, maps = _cartesian()
    made = apps.pocsense(kspace, maps, **{"maxiter": 10, **arguments})
    scale = float(made.abs().max())
    assert float((_range(made, maps, (-2, -1)) - made).abs().max()) / scale < 1e-4


def test_the_sweep_is_the_projections_in_order():
    """``pocs`` applies every projection in turn and keeps nothing else, so a
    sweep is the composition and a run is that composition repeated."""
    from bartorch import optim

    first = torch.zeros(4, dtype=torch.complex64)
    steps: list[str] = []

    def one(x):
        steps.append("one")
        return x + 1.0

    def half(x):
        steps.append("half")
        return x * 0.5

    answer = POCS([one, half], maxiter=3)(first)

    assert steps == ["one", "half", "one", "half", "one", "half"]
    # x -> (x + 1) / 2 from zero: 1/2, 3/4, 7/8.
    assert torch.allclose(answer, torch.full((4,), 0.875, dtype=torch.complex64))


def test_a_sweep_starts_where_it_is_told():
    from bartorch import optim

    block = optim.POCSBlock([lambda x: x * 2.0])
    y = torch.ones(3, dtype=torch.complex64)

    assert torch.equal(block.start(y).x, torch.zeros(3, dtype=torch.complex64))
    assert torch.equal(block.start(y, None, y).x, y)
    assert torch.equal(block.output(block(block.start(y, None, y))), 2.0 * y)


def test_a_term_is_taken_as_its_projection():
    """``pocs`` calls a projection with ``mu = 1``, so a term enters as its
    proximal operator at that step size."""
    from bartorch import optim, priors

    x = torch.tensor([4.0, -2.0, 0.5], dtype=torch.complex64)
    term = priors.L2(0.25)

    swept = POCS([term], maxiter=1)(x, None, x)

    assert torch.allclose(swept, x / 1.25)


def test_a_sweep_of_nothing_is_refused():
    from bartorch import optim

    with pytest.raises(ValueError, match="no projections"):
        POCS([], maxiter=1)(torch.zeros(2, dtype=torch.complex64))


def test_a_projection_has_to_be_one():
    from bartorch import optim

    with pytest.raises(TypeError, match="callable on a tensor"):
        optim.POCSBlock([3])


# --- nlinv_pics ------------------------------------------------------------
#
# Pinned against the object the data was made from, not against BART.


def _relative_error(image: torch.Tensor, truth: torch.Tensor) -> float:
    image, truth = image.abs(), truth.abs()
    image = image * (truth.norm() / image.norm())
    return float((image - truth).norm() / truth.norm())


def test_nlinv_pics_returns_the_object_behind_cartesian_coils():
    sens = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    truth = torch.as_tensor(bt.phantom(SIZE)).to(torch.complex64)
    kspace = bartorch.fft(sens * truth, (-1, -2))
    assert _relative_error(apps.nlinv_pics(kspace), truth) < 0.2


def test_nlinv_pics_returns_the_object_along_a_trajectory():
    size = 32
    traj, _, measured = _radial(size=size)
    truth = torch.as_tensor(bt.phantom(size)).to(torch.complex64)
    image = apps.nlinv_pics(measured, traj=traj)
    assert image.shape == truth.shape
    # 32 spokes limit the error: pics with the true maps is 0.26 on this data.
    assert _relative_error(image, truth) < 0.3


@pytest.mark.parametrize("first, last", [(0, 15), (0, 23), (8, 31), (16, 31)])
def test_partial_fourier_is_the_side_sampled_beyond_the_widest_gap(first, last):
    from bartorch.apps._partial_fourier import _partial_fourier

    sampled = np.zeros((32, 4), dtype=bool)
    sampled[first : last + 1] = True
    fraction, high = _partial_fourier(sampled, axis=0)
    missing = max(first, 31 - last)
    if missing == 0:
        assert (fraction, high) == (1.0, False)
    else:
        assert fraction == pytest.approx((32 - missing) / 32)
        assert high == (first > 31 - last)


def test_undersampling_alone_is_not_partial_fourier():
    from bartorch.apps._partial_fourier import _partial_fourier

    sampled = np.zeros((32, 4), dtype=bool)
    sampled[::3] = True
    assert _partial_fourier(sampled, axis=0) == (1.0, False)


def test_an_even_axis_without_its_unpaired_first_line_is_not_partial_fourier():
    sampled = np.zeros((32, 4), dtype=bool)
    sampled[1:] = True
    assert apps.partial_fourier_range(sampled, 0) is None


def test_the_partial_fourier_range_is_the_acquired_lines():
    sampled = torch.zeros((4, 32), dtype=torch.bool)
    sampled[:, 8:] = True
    assert apps.partial_fourier_range(sampled, -1) == (8, 31)
    assert apps.partial_fourier_range(sampled, 0) is None


@pytest.mark.parametrize("keep", [slice(0, 22), slice(10, SIZE)])
def test_the_partial_fourier_phase_is_the_phase_of_a_smoothly_phased_object(keep):
    _, truth = _cartesian_object()
    y = torch.linspace(-1, 1, SIZE)[:, None]
    phase = torch.exp(1j * (0.8 * y + 0.4 * y.mT)).to(torch.complex64)
    image = truth * phase
    sampled = torch.zeros((SIZE, SIZE), dtype=torch.bool)
    sampled[keep] = True
    kspace = bartorch.fft(image, (-1, -2), unitary=True) * sampled
    zero_filled = bartorch.fft(kspace, (-1, -2), inverse=True, unitary=True)
    estimate = apps.partial_fourier_phase(zero_filled.reshape(SIZE, SIZE), sampled)
    inside = truth.abs() > 0.1 * truth.abs().max()
    error = torch.angle(estimate * phase.conj())[inside]
    assert float(error.abs().median()) < 0.1


def _cartesian_object():
    sens = bt.coils(grid=bt.grid(size=(SIZE, SIZE, 1)), first_channels=COILS)[:, 0]
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    truth = torch.as_tensor(bt.phantom(SIZE)).to(torch.complex64)
    return sens, truth


@pytest.mark.parametrize("keep", [slice(0, 18), slice(6, SIZE)])
def test_nlinv_pics_completes_the_side_of_k_space_that_was_not_acquired(keep):
    sens, truth = _cartesian_object()
    kspace = bartorch.fft(sens * truth, (-1, -2))
    partial = torch.zeros_like(kspace)
    partial[:, keep] = kspace[:, keep]
    image = apps.nlinv_pics(partial)
    assert image.shape == truth.shape
    assert _relative_error(image, truth) < 0.3


def test_nlinv_pics_takes_one_coil_with_unit_sensitivity():
    _, truth = _cartesian_object()
    kspace = bartorch.fft(truth, (-1, -2)).reshape(1, SIZE, SIZE)
    assert _relative_error(apps.nlinv_pics(kspace), truth) < 0.2


def test_nlinv_pics_takes_one_coil_along_a_trajectory():
    size = 32
    traj = bt.traj(readout=size, spokes=size, radial=True, golden=True)
    truth = torch.as_tensor(bt.phantom(size)).to(torch.complex64)
    encoding = linop.NoncartesianSense(
        torch.ones(1, size, size, dtype=torch.complex64), (size, size), traj=traj
    )
    measured = bt.noise(encoding(truth), variance=1e-6, seed=7).reshape(1, size, size)
    assert _relative_error(apps.nlinv_pics(measured, traj=traj), truth) < 0.4


# --- the apps nlinv_pics is composed of ------------------------------------
#
# `nlinv_pics` is `nlinv_maps`, `pics` and `partial_fourier` in sequence.
# `nlinv_maps` and `partial_fourier` are pinned against what they are defined
# to give -- a unit root sum of squares, the object a real-valued image was
# made from -- and `nlinv_pics` against the three written out, with every
# argument that it forwards set away from its default.


def _acquired(kspace: torch.Tensor, keep: slice) -> torch.Tensor:
    """``kspace`` with only the lines ``keep`` of its first encoded axis acquired."""
    partial = torch.zeros_like(kspace)
    partial[:, keep] = kspace[:, keep]
    return partial


@pytest.mark.parametrize("keep", [slice(0, 18), slice(6, SIZE)], ids=["low", "high"])
def test_nlinv_pics_is_nlinv_maps_then_pics_then_partial_fourier(keep):
    sens, truth = _cartesian_object()
    partial = _acquired(bartorch.fft(sens * truth, (-1, -2)), keep)
    sampled = partial.abs().sum(dim=0) > 0

    maps = apps.nlinv_maps(partial, size=16, phase_pole=0)
    image = apps.pics(
        partial[:, None], maps[:, None], regularizers=priors.Wavelet((-1, -2), 0.01), maxiter=10
    )
    composed = apps.partial_fourier(image.reshape(SIZE, SIZE), sampled)

    ours = apps.nlinv_pics(partial, wavelet=0.01, iterations=10, size=16, phase_pole=0)
    assert torch.equal(ours, composed)


def test_nlinv_pics_is_nlinv_maps_then_pics_then_partial_fourier_for_a_volume():
    partial = _acquired(bt.phantom((12, 12, 12), coils=COILS, kspace=True), slice(4, 12))
    sampled = partial.abs().sum(dim=0) > 0

    maps = apps.nlinv_maps(partial, size=8)
    image = apps.pics(partial, maps, regularizers=priors.Wavelet((-1, -2, -3), 0.01), maxiter=10)
    composed = apps.partial_fourier(image.reshape(sampled.shape), sampled)

    ours = apps.nlinv_pics(partial, wavelet=0.01, iterations=10, size=8)
    assert torch.equal(ours, composed)


@pytest.fixture
def _one_thread():
    """Threads sum FINUFFT's spreading in the order they finish; one does not."""
    bartorch.set_num_threads(1)
    yield
    bartorch.set_num_threads(os.cpu_count() or 1)
    _finufft.set_threads(0)


def test_nlinv_pics_is_nlinv_maps_then_pics_along_a_trajectory(_one_thread):
    """To round-off rather than the bits, as for ``pics`` itself: under
    ``eigen_step`` a second call differs by the start of BART's power
    iteration, which on macOS reaches 1.4e-4 of the peak.  On one thread, as
    the 32 spokes within ``radius=8`` fit a grid of 16 points so loosely that
    the order of a threaded sum moves the maps by 2e-2.  The tolerance is 1e-3
    of the peak, far below the 0.14 by which a ``radius`` that is not
    forwarded changes the image."""
    traj, _, measured = _radial()

    maps = apps.nlinv_maps(measured, traj, radius=8.0)
    composed = apps.pics(
        measured,
        maps,
        traj=traj,
        regularizers=priors.Wavelet((-1, -2), 0.01),
        maxiter=10,
        eigen_step=True,
    ).reshape(maps.shape[-2:])

    ours = apps.nlinv_pics(measured, traj=traj, wavelet=0.01, iterations=10, radius=8.0)
    assert float((ours - composed).abs().max()) < 1e-3 * float(composed.abs().max())


# --- nlinv_maps ------------------------------------------------------------

#: What ``nlinv_maps`` takes, with the shape of the maps it gives for each.
_MAPS_INPUTS = [
    ("slice", (COILS, SIZE, SIZE)),
    ("volume", (COILS, 12, 12, 12)),
    ("trajectory", (COILS, 32, 32)),
]


def _coil_data(kind: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """k-space of ``COILS`` coils in one of the forms ``nlinv_maps`` takes, and its trajectory."""
    if kind == "volume":
        return bt.phantom((12, 12, 12), coils=COILS, kspace=True), None
    if kind == "trajectory":
        traj, _, measured = _radial()
        return measured, traj
    sens, truth = _cartesian_object()
    return bartorch.fft(sens * truth, (-1, -2)), None


@pytest.mark.parametrize(("kind", "shape"), _MAPS_INPUTS)
def test_nlinv_maps_have_unit_root_sum_of_squares_over_the_coils(kind, shape):
    kspace, traj = _coil_data(kind)
    maps = apps.nlinv_maps(kspace, traj)
    assert maps.shape == shape
    rss = maps.abs().square().sum(dim=0).sqrt()
    assert torch.allclose(rss, torch.ones_like(rss), atol=1e-5)


@pytest.mark.parametrize(("kind", "shape"), _MAPS_INPUTS[:2])
def test_a_given_sobolev_weight_is_the_one_nlinv_fits_the_maps_with(kind, shape, monkeypatch):
    from bartorch.apps import _calibration

    given = []
    fit = _calibration.tools.nlinv

    def recorded(*args, **kwargs):
        given.append(kwargs.get("alpha"))
        return fit(*args, **kwargs)

    monkeypatch.setattr(_calibration.tools, "nlinv", recorded)
    kspace, traj = _coil_data(kind)
    apps.nlinv_maps(kspace, traj, size=8, sobolev=0.5)
    assert given == [0.5]


@pytest.mark.parametrize(("kind", "shape"), _MAPS_INPUTS[:2])
def test_nlinv_maps_are_fitted_on_the_device_of_the_kspace_and_agree_with_the_host(
    kind, shape, device
):
    kspace, traj = _coil_data(kind)
    host = apps.nlinv_maps(kspace, traj, size=8)
    maps = apps.nlinv_maps(kspace.to(device), traj, size=8)

    assert maps.device.type == device
    assert maps.shape == shape
    error = (maps.cpu() - host).abs().max() / host.abs().max()
    assert float(error) < 1e-3


@pytest.mark.parametrize(("kind", "shape"), _MAPS_INPUTS)
def test_nlinv_maps_of_one_coil_are_ones(kind, shape):
    kspace, traj = _coil_data(kind)
    maps = apps.nlinv_maps(kspace[:1], traj)
    assert maps.shape == (1, *shape[1:])
    assert torch.equal(maps, torch.ones_like(maps))


@pytest.mark.parametrize(("kind", "shape"), _MAPS_INPUTS)
def test_nlinv_maps_detect_phase_poles_only_when_asked(kind, shape, caplog):
    """BART logs the circle its pole detection integrates the phase around
    each time the detection runs: under ``phase_pole=0``, and never without it."""
    kspace, traj = _coil_data(kind)
    detected = []
    for phase_pole in (None, 0):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="bartorch.bart"):
            bartorch.set_debug_level(4)
            try:
                maps = apps.nlinv_maps(kspace, traj, phase_pole=phase_pole)
            finally:
                bartorch.set_debug_level(1)
        assert maps.shape == shape
        detected.append(sum("Circle diameter" in m for m in caplog.messages))
    assert detected[0] == 0
    assert detected[1] > 0


@pytest.mark.parametrize(("partitions", "refused"), [(2, True), (3, False)])
def test_nlinv_maps_detect_phase_poles_only_in_a_volume_thicker_than_the_detection_circle(
    partitions, refused
):
    """BART's circle is a twentieth of the longest axis of the grid ``nlinv``
    runs on, rounded up: 2 points on the 24 central lines of a 64-point plane
    (it would be 4 on the plane itself), and an axis no longer than it is
    refused."""
    image = bartorch.fft(bt.phantom(64, coils=COILS, kspace=True)[:, 0], (-1, -2), inverse=True)
    slab = bartorch.fft(image[:, None].repeat(1, partitions, 1, 1), (-1, -2, -3))
    if refused:
        with pytest.raises(bartorch.BartError, match=r"0 < odims\[i\]"):
            apps.nlinv_maps(slab, phase_pole=0)
    else:
        assert apps.nlinv_maps(slab, phase_pole=0).shape == slab.shape


def test_nlinv_maps_on_the_central_lines_are_those_of_the_central_lines_zero_filled():
    """Fitting the central lines on their own grid, with the Sobolev ``a``
    scaled to it, gives the maps of ``nlinv`` on the zero-filled full grid:
    within 2e-2 of parallel at every voxel of the object, and 1e-3 at half of
    them. ``a`` left at BART's default gives smoother maps, 0.38 at the
    worst voxel."""
    sens = bt.coils(grid=bt.grid(size=(64, 64, 1)), first_channels=8)[:, 0]
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    truth = torch.as_tensor(bt.phantom(64)).to(torch.complex64)
    kspace = bartorch.fft(sens * truth, (-1, -2))
    low = torch.zeros_like(kspace)
    low[:, 20:44, 20:44] = kspace[:, 20:44, 20:44]
    _, full = bt.nlinv(low[:, None], maps=1, return_sensitivities=True)
    full = full.reshape(kspace.shape)
    full = full / bartorch.rss(full, axes=(0,), keepdim=True)

    maps = apps.nlinv_maps(kspace)
    parallel = (full.conj() * maps).sum(dim=0).abs()[truth.abs() > 0]
    assert float(parallel.min()) > 0.98
    assert float(parallel.median()) > 0.999


def _full_grid_radial_maps(kspace, traj, shape, radius=12.0):
    """``nlinv -t`` on the whole grid, the samples beyond ``radius`` zeroed."""
    centre = traj.real.square().sum(dim=-1).sqrt() <= radius
    _, maps = bt.nlinv(
        (kspace * centre)[..., None],
        traj=traj,
        maps=1,
        return_sensitivities=True,
        dims=(*shape[::-1], 1)[:3],
    )
    maps = maps.reshape(kspace.shape[0], *shape)
    return maps / bartorch.rss(maps, axes=(0,), keepdim=True)


def _kooshball(size, spokes):
    """Full spokes through the centre of a ``size``-cube, in random directions."""
    directions = torch.randn(spokes, 3, generator=torch.Generator().manual_seed(0))
    directions = directions / directions.norm(dim=-1, keepdim=True)
    radii = torch.arange(size, dtype=torch.float32) - size / 2
    return (directions[:, None, :] * radii[None, :, None]).contiguous()


def test_nlinv_maps_of_the_central_samples_of_a_plane_are_those_of_the_whole_grid():
    """Fitting the samples within ``radius`` on a grid of ``2 radius`` points,
    with the Sobolev ``a`` scaled to it, gives the maps of ``nlinv -t`` on the
    whole grid with the other samples zeroed: within 2e-2 of parallel at every
    voxel of the object, and 1e-3 at half of them."""
    traj, _, measured = _radial()
    full = _full_grid_radial_maps(measured, traj, (32, 32))

    maps = apps.nlinv_maps(measured, traj)
    assert maps.shape == full.shape
    inside = torch.as_tensor(bt.phantom(32)).abs() > 0
    parallel = (full.conj() * maps).sum(dim=0).abs()[inside]
    assert float(parallel.min()) > 0.98
    assert float(parallel.median()) > 0.999


def test_nlinv_maps_along_a_3d_trajectory_are_closer_to_the_coils_than_the_whole_grid_fit():
    """The whole-grid fit takes the zeroed samples beyond ``radius`` for
    measurements of zero; fitting the central samples alone does not.  On a
    32-cube the two agree to 0.99 at half the voxels of the object, and the
    worst voxel of the new maps is 0.77 from parallel to the coils that made
    the data, against 0.74 for the whole-grid fit."""
    size = 32
    sens = bt.coils(grid=bt.grid(size=(size,) * 3), first_channels=COILS)
    sens = sens / bartorch.rss(sens, axes=(0,), keepdim=True)
    truth = torch.as_tensor(bt.phantom((size,) * 3)).to(torch.complex64)
    traj = _kooshball(size, 1000)
    measured = bartorch.nufft(sens * truth, traj)[..., 0]
    full = _full_grid_radial_maps(measured, traj, (size,) * 3)

    maps = apps.nlinv_maps(measured, traj, shape=(size,) * 3)
    assert maps.shape == (COILS, size, size, size)
    inside = truth.abs() > 0
    assert float((full.conj() * maps).sum(dim=0).abs()[inside].median()) > 0.98
    true = (sens.conj() * maps).sum(dim=0).abs()[inside].min()
    assert float(true) > float((sens.conj() * full).sum(dim=0).abs()[inside].min())


# --- partial_fourier -------------------------------------------------------


def _smooth_object(size: int = SIZE) -> torch.Tensor:
    """A real-valued, positive image: three Gaussians a few voxels wide, clear of the edges."""
    axis = torch.arange(size, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    image = torch.zeros(size, size)
    for centre_y, centre_x, amplitude, width in (
        (0.50, 0.50, 1.0, 2.0),
        (0.35, 0.62, 0.7, 1.4),
        (0.66, 0.38, 0.5, 1.2),
    ):
        distance = (y - centre_y * size) ** 2 + (x - centre_x * size) ** 2
        image += amplitude * torch.exp(-distance / (2 * width**2))
    return image.to(torch.complex64)


def _distance(image: torch.Tensor, truth: torch.Tensor) -> float:
    return float((image - truth).norm() / truth.norm())


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("keep", [slice(0, 14), slice(10, SIZE)], ids=["low", "high"])
def test_partial_fourier_recovers_a_real_object_from_one_side_of_k_space(axis, keep):
    """The k-space of a real-valued object is Hermitian, so 14 of 24 lines taken
    from either end determine the rest.  The completed image is within 1e-2 of
    the object in relative L2 norm; the zero-filled image is outside 0.1, so
    the tolerance separates the two."""
    truth = _smooth_object()
    sampled = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    sampled[(slice(None),) * axis + (keep,)] = True
    kspace = bartorch.fft(truth, (-1, -2), unitary=True) * sampled
    zero_filled = bartorch.fft(kspace, (-1, -2), inverse=True, unitary=True)

    completed = apps.partial_fourier(zero_filled, sampled)

    assert completed.shape == truth.shape
    assert _distance(completed, truth) < 1e-2
    assert _distance(zero_filled, truth) > 0.1


@pytest.mark.parametrize(
    "lines",
    [
        (slice(None), slice(None)),
        (slice(None, None, 3), slice(None)),
        (slice(None, None, 3), slice(None, None, 2)),
    ],
    ids=["fully sampled", "every third line", "both axes undersampled"],
)
def test_partial_fourier_leaves_an_image_with_no_one_sided_axis_unchanged(lines):
    image = torch.randn(
        SIZE, SIZE, dtype=torch.complex64, generator=torch.Generator().manual_seed(0)
    )
    sampled = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    sampled[lines] = True
    assert torch.equal(apps.partial_fourier(image, sampled), image)


def test_partial_fourier_refuses_a_mask_of_another_shape():
    image = torch.zeros(SIZE, SIZE, dtype=torch.complex64)
    with pytest.raises(ValueError, match="sampled has shape"):
        apps.partial_fourier(image, torch.ones(SIZE, dtype=torch.bool))


def test_a_basis_on_a_grid_is_refused_rather_than_ignored():
    kspace, maps = _cartesian()
    with pytest.raises(ValueError, match="basis"):
        apps.pics(kspace, maps, basis=torch.ones(1, 1), maxiter=1)


def _disc_kspace() -> tuple[torch.Tensor, torch.Tensor]:
    """k-space of ``COILS`` coils over a disc of radius 16 on a 64-point plane, and the disc."""
    sens = bt.coils(grid=bt.grid(size=(64, 64, 1)), first_channels=COILS)[:, 0]
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    disc = (y - 32) ** 2 + (x - 32) ** 2 <= 16**2
    return bartorch.fft(sens * disc.to(torch.complex64), (-1, -2)), disc


def test_cropped_nlinv_maps_are_zero_outside_the_object_and_unchanged_inside_it():
    kspace, disc = _disc_kspace()
    full = apps.nlinv_maps(kspace)
    cropped = apps.nlinv_maps(kspace, crop=0.8)
    far = torch.ones_like(disc)
    far[8:56, 8:56] = False
    core = torch.zeros_like(disc)
    core[24:40, 24:40] = True
    assert float(cropped[:, far].abs().max()) == 0.0
    assert torch.equal(cropped[:, core], full[:, core])


def test_a_margin_grows_the_support_of_cropped_nlinv_maps_by_a_ball_of_that_radius():
    kspace, _ = _disc_kspace()
    tight = (apps.nlinv_maps(kspace, crop=0.8).abs().sum(0) > 0).sum()
    grown = apps.nlinv_maps(kspace, crop=0.8, margin=3).abs().sum(0) > 0
    assert int(grown.sum()) > int(tight)


def test_a_cropped_support_is_one_convex_region_even_where_the_eigenvalue_splits_the_object():
    sens = bt.coils(grid=bt.grid(size=(64, 64, 1)), first_channels=COILS)[:, 0]
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    left = (y - 32) ** 2 + (x - 12) ** 2 <= 7**2
    right = (y - 32) ** 2 + (x - 52) ** 2 <= 7**2
    kspace = bartorch.fft(sens * (left | right).to(torch.complex64), (-1, -2))
    cropped = apps.nlinv_maps(kspace, crop=0.8)
    assert float(cropped[:, 32, 30:35].abs().min()) > 0.0
    assert float(cropped[:, :4, :4].abs().max()) == 0.0


@pytest.mark.parametrize(
    "points", [[], [(1, 2)], [(1, 1), (1, 3), (1, 5)]], ids=["empty", "point", "collinear"]
)
def test_a_support_with_no_area_crops_nothing(points):
    from bartorch.apps._calibration import _convex_hull

    mask = np.zeros((1, 8, 8), dtype=bool)
    for y, x in points:
        mask[0, y, x] = True
    assert _convex_hull(mask, (1, 16, 16)).all()


def test_a_coarse_support_is_hulled_onto_the_finer_grid_of_the_same_field_of_view():
    from bartorch.apps._calibration import _convex_hull

    coarse = np.zeros((1, 8, 8), dtype=bool)
    coarse[0, 2:6, 2:6] = True
    fine = _convex_hull(coarse, (1, 32, 32))
    assert fine[0, 16, 16] and fine[0, 9, 9] and fine[0, 21, 21]
    assert not fine[0, 2, 2] and not fine[0, 29, 29]


@pytest.mark.parametrize("partitions", [4, 9, 12])
def test_a_crop_of_a_thin_slab_keeps_the_object_and_drops_the_air_beside_it(partitions):
    sens = bt.coils(grid=bt.grid(size=(32, 32, partitions)), first_channels=COILS)
    z, y, x = torch.meshgrid(
        torch.arange(partitions), torch.arange(32), torch.arange(32), indexing="ij"
    )
    lens = (y - 16) ** 2 + (x - 16) ** 2 + (8 * (z - partitions // 2) / partitions) ** 2 <= 8**2
    kspace = bartorch.fft(sens * lens.to(torch.complex64), (-1, -2, -3))
    cropped = apps.nlinv_maps(kspace, crop=0.8)
    middle = cropped[:, partitions // 2]
    assert float(middle[:, 14:18, 14:18].abs().min()) > 0.0
    assert float(middle[:, :2, :2].abs().max()) == 0.0


def test_nlinv_maps_refuse_a_crop_along_a_trajectory():
    kspace, traj = _coil_data("trajectory")
    with pytest.raises(ValueError, match="Cartesian"):
        apps.nlinv_maps(kspace, traj, crop=0.8)
