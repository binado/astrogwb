"""The rescaled reference-redshift spectrum, its catalog, and its quadrature."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import pytest
from astrogwb_mock_population import (
    EXTRINSIC_SITES,
    FIDUCIALS,
    INTRINSIC_DENSITY_SITES,
    MOCK_EVENT_RATE,
    bns_reference_catalog,
    build_reference_catalog,
    build_reference_spectrum,
    draw_bns_sources,
    uniform_source_model,
)
from tolerances import assert_close, assert_converges

from astrogwb.background.importance import CatalogBackground, ReferenceCatalog
from astrogwb.background.importance.spectrum import (
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
)
from astrogwb.constants import SECONDS_PER_YEAR
from astrogwb.cosmology import gw_distance_ratio, log_gw_em_ratio, luminosity_distance
from astrogwb.distributions.mass import MaxOfTwoUniformsDistribution
from astrogwb.populations._handlers import Sampling
from astrogwb.rates import GaussLegendre
from astrogwb.utils import gauss_legendre_nodes_weights
from astrogwb.waveform import WaveformConfig, inclination_factor, waveform_generator

#: Relative second moment <P^2>/<P>^2 for unit-mean inclination response draws.
INCLINATION_SECOND_MOMENT = 355.0 / 252.0

#: The observed grid of the comparisons: four 10 Hz bins from 20 Hz.
OBSERVED_WAVEFORM = WaveformConfig(
    approximant="AnalyticInspiral",
    minimum_frequency=20.0,
    maximum_frequency=50.0,
    reference_frequency=20.0,
    sampling_frequency=128.0,
    frequency_resolution=10.0,
)

#: Redshift nodes of the comparisons.
NUM_NODES = 3

#: The mass-pair target of the reweighted comparisons: wider than the proposal's
#: lower edge, so some weights exceed one.
SHIFTED_MASSES = {"minimum_mass": 0.9, "mass_width": 1.6}

#: Observation time of the shot-noise comparisons, in years.
OBSERVATION_TIME = 1.0

#: Log-grid resolutions stepped across for second-order convergence checks.
CONVERGENCE_RESOLUTIONS: tuple[float, ...] = (0.4, 0.2, 0.1, 0.05)


def _covariance(model: CatalogBackground, params: dict[str, Any]) -> np.ndarray:
    """The physical covariance of a realization over :data:`OBSERVATION_TIME`, ``(F, F)``."""
    seconds = OBSERVATION_TIME * SECONDS_PER_YEAR
    moment = model(params, second_moment=True).intensity_second_moment
    return np.asarray(moment) / seconds


def _bin_variance(model: CatalogBackground, params: dict[str, Any]) -> np.ndarray:
    """The per-bin shot-noise variance, ``(F,)``."""
    return np.diag(_covariance(model, params))


@dataclass(frozen=True)
class ReferenceSetup:
    """What a test needs to draw and bind one reference catalog."""

    waveform: WaveformConfig
    fiducials: dict[str, float]
    num_samples: int
    minimum_redshift: float
    maximum_redshift: float
    n_grid: int


def _with_resolution(setup: ReferenceSetup, resolution: float) -> ReferenceSetup:
    """Return ``setup`` with its reference waveform resolution set to ``resolution``."""
    return ReferenceSetup(
        waveform=setup.waveform.model_copy(update={"frequency_resolution": resolution}),
        fiducials=setup.fiducials,
        num_samples=setup.num_samples,
        minimum_redshift=setup.minimum_redshift,
        maximum_redshift=setup.maximum_redshift,
        n_grid=setup.n_grid,
    )


def _log_grid_step(waveform: WaveformConfig) -> float:
    """Return the uniform step size ``Delta ln f`` of a logarithmic grid."""
    frequencies = np.asarray(waveform_generator(waveform).frequencies)
    return float(np.log(frequencies[-1] / frequencies[0]) / (frequencies.size - 1))


@pytest.fixture
def reference_setup() -> ReferenceSetup:
    """Six closed-form draws, on a fine log grid covering every rescaled query.

    Queries reach ``50 Hz * (1 + 5) / (1 + 0.1)``, about 273 Hz; the analytic
    inspiral ends far above that for these masses, so a comparison sees only
    the rescaling and the interpolation.
    """
    return ReferenceSetup(
        waveform=OBSERVED_WAVEFORM.model_copy(
            update={
                "frequency_spacing": "log",
                "maximum_frequency": 300.0,
                "frequency_resolution": 0.02,
            }
        ),
        fiducials={
            "H0": 67.66,
            "Omega_m": 0.3096,
            "gamma": 1.42,
            "kappa": 4.62,
            "z_peak": 1.84,
            "R0": 770.0,
            "minimum_mass": 1.0,
            "mass_width": 1.5,
        },
        num_samples=6,
        minimum_redshift=0.1,
        maximum_redshift=5.0,
        # Fine: the brute force reads the table, the spectrum the closed
        # form, and they agree only to the table's interpolation error.
        n_grid=8192,
    )


def _samples(
    setup: ReferenceSetup,
    key: jax.Array,
    *,
    sampling: Sampling = "random",
    num_samples: int | None = None,
) -> dict[str, np.ndarray]:
    """Intrinsic draws of the mock population at the setup's fiducials."""
    return draw_bns_sources(
        setup.fiducials,
        key,
        setup.num_samples if num_samples is None else num_samples,
        sampling=sampling,
    )


def _catalog(
    setup: ReferenceSetup,
    key: jax.Array,
    *,
    samples: dict[str, np.ndarray] | None = None,
    reference_redshift: float | None = None,
    waveform: WaveformConfig | None = None,
) -> ReferenceCatalog:
    """The reference catalog of ``samples``, at the window's lower edge by default."""
    return bns_reference_catalog(
        waveform_generator(setup.waveform if waveform is None else waveform),
        _samples(setup, key) if samples is None else samples,
        setup.fiducials,
        reference_redshift=(
            setup.minimum_redshift if reference_redshift is None else reference_redshift
        ),
    )


def _spectrum(
    catalog: ReferenceCatalog,
    setup: ReferenceSetup,
    *,
    minimum_redshift: float | None = None,
    **settings: Any,
) -> CatalogBackground:
    """``catalog`` bound to the mock rate on the setup's interval and observed grid."""
    settings.setdefault(
        "frequencies", np.asarray(waveform_generator(OBSERVED_WAVEFORM).frequencies)
    )
    settings.setdefault("num_redshift_nodes", NUM_NODES)
    return build_reference_spectrum(
        catalog,
        minimum_redshift=(
            setup.minimum_redshift if minimum_redshift is None else minimum_redshift
        ),
        maximum_redshift=setup.maximum_redshift,
        **settings,
    )


def test_reference_inclination_is_face_on() -> None:
    assert float(inclination_factor(0.0)) == pytest.approx(2.0, rel=1e-14)


@pytest.mark.integration
def test_importance_path_does_not_construct_a_redshift_distribution(
    reference_setup: ReferenceSetup, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("importance should not construct a redshift distribution")

    monkeypatch.setattr(
        "astrogwb.distributions.redshift.base.RedshiftDistribution.__init__", fail
    )
    catalog = _catalog(reference_setup, jax.random.key(41))
    model = _spectrum(catalog, reference_setup)
    assert np.all(np.isfinite(model.spectral_density(reference_setup.fiducials)))


def test_inclination_second_moment_is_the_isotropic_ratio_of_moments() -> None:
    # g is a polynomial of degree four in cos(iota), so five nodes integrate
    # g**2 exactly under the isotropic (uniform in cos) average.
    cosine, weights = gauss_legendre_nodes_weights(-1.0, 1.0, 5)
    factor = np.asarray(inclination_factor(np.arccos(np.asarray(cosine))))
    second_moment = np.sum(np.asarray(weights) * factor**2) / 2.0
    assert second_moment / 0.8**2 == pytest.approx(INCLINATION_SECOND_MOMENT, rel=1e-13)


@pytest.mark.integration
def test_sobol_reference_catalog_stratifies_the_primary_mass(
    reference_setup: ReferenceSetup,
) -> None:
    """Pinned sites take no coordinate, so the primary mass takes the first."""
    key = jax.random.key(41)
    samples = _samples(reference_setup, key, sampling="sobol", num_samples=8)
    catalog = _catalog(reference_setup, key, samples=samples)

    assert not set(EXTRINSIC_SITES) & catalog.intrinsic.keys()
    assert catalog.reference_redshift == 0.1
    np.testing.assert_array_equal(samples["inclination"], 0.0)
    fiducials = reference_setup.fiducials
    primary = MaxOfTwoUniformsDistribution(
        fiducials["minimum_mass"], fiducials["mass_width"]
    )
    cells = np.floor(
        np.asarray(primary.cdf(np.asarray(catalog.intrinsic["source_frame_mass_1"])))
        * 8
    )
    np.testing.assert_array_equal(np.sort(cells), np.arange(8))


@pytest.mark.parametrize("site", ["redshift", "luminosity_distance", "inclination"])
def test_reference_catalog_rejects_reserved_intrinsic_sites(
    reference_setup: ReferenceSetup, site: str
) -> None:
    samples = _samples(reference_setup, jax.random.key(41))
    with pytest.raises(ValueError, match="intrinsic_sites must exclude"):
        ReferenceCatalog.from_samples(
            waveform_generator(reference_setup.waveform),
            samples,
            intrinsic_sites=(*INTRINSIC_DENSITY_SITES, site),
            proposal_log_prob=np.zeros(reference_setup.num_samples),
            reference_redshift=0.1,
            parameters=reference_setup.fiducials,
        )


def test_reference_catalog_rejects_a_misshapen_proposal_log_prob(
    reference_setup: ReferenceSetup,
) -> None:
    samples = _samples(reference_setup, jax.random.key(41))
    with pytest.raises(ValueError, match="proposal_log_prob must have shape"):
        ReferenceCatalog.from_samples(
            waveform_generator(reference_setup.waveform),
            samples,
            intrinsic_sites=INTRINSIC_DENSITY_SITES,
            proposal_log_prob=np.zeros(reference_setup.num_samples + 1),
            reference_redshift=0.1,
            parameters=reference_setup.fiducials,
        )


def _spectrum_on_nodes(
    setup: ReferenceSetup,
    key: jax.Array,
    params: dict[str, float],
    target: Mapping[str, float] | None,
    *,
    covariance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The quadrature by brute force: every draw generated at every node.

    No rescaling: the waveform is generated in the observer frame at each node,
    at the gravitational-wave distance of ``params``. The event rate is the
    quadrature's. Returns the spectrum and its shot-noise variance over
    :data:`OBSERVATION_TIME`, the latter from each node's power at the target
    distance, squared, or the full covariance with ``covariance``. ``target``
    holds the intrinsic hyperparameters of the importance weights, or ``None``
    for unit weights.
    """
    nodes, weights = GaussLegendre(
        NUM_NODES, setup.minimum_redshift, setup.maximum_redshift
    ).nodes_and_weights()
    nodes, weights = np.asarray(nodes), np.asarray(weights)
    samples = _samples(setup, key)
    count = setup.num_samples
    if target is None:
        importance = np.ones(count)
    else:
        intrinsic = {k: v for k, v in samples.items() if k != "inclination"}
        proposal = uniform_source_model(setup.fiducials).log_prob(intrinsic)
        importance = np.exp(
            np.asarray(uniform_source_model(target).log_prob(intrinsic) - proposal)
        )
    distance = np.asarray(
        luminosity_distance(nodes, params["H0"], params["Omega_m"])
        * gw_distance_ratio(nodes, params)
    )
    # Node-major: row ``j * count + k`` is source ``k`` at node ``j``.
    rows = {
        name: np.tile(np.asarray(values), nodes.size)
        for name, values in samples.items()
    }
    rows["redshift"] = np.repeat(nodes, count)
    rows["luminosity_distance"] = np.repeat(distance, count)
    # Independent inclination integral: generate actual waveforms at each
    # Gauss-Legendre node, rather than using the production moment constants.
    cosine, orientation_weights = np.polynomial.legendre.leggauss(5)
    generator = waveform_generator(OBSERVED_WAVEFORM)
    powers = np.stack(
        [
            np.asarray(
                jax.jit(generator.intensity)(
                    {**rows, "inclination": np.full(count * nodes.size, np.arccos(c))}
                )
            ).T
            for c in cosine
        ]
    ).reshape(5, -1, nodes.size, count)
    event_rate = weights * np.asarray(MOCK_EVENT_RATE.differential_rate(nodes, params))
    scatter = (OBSERVATION_TIME * SECONDS_PER_YEAR) ** -1
    spectrum = np.einsum(
        "l,lfzn,z,n->f", orientation_weights / 2, powers, event_rate, importance
    )
    if covariance:
        raw_product = np.einsum(
            "l,lfzn,lgzn,z,n->fg",
            orientation_weights / 2,
            powers,
            powers,
            event_rate,
            importance,
        )
        return spectrum / count, raw_product * scatter / count
    variance = np.einsum(
        "l,lfzn,z,n->f", orientation_weights / 2, powers**2, event_rate, importance
    )
    return spectrum / count, variance * scatter / count


def _rescaled_ladder_and_oracle(
    setup: ReferenceSetup,
    target: Mapping[str, float] | None,
    points: list[dict[str, float]],
    *,
    variance: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, list[float]]:
    """Rescaled predictions across ``CONVERGENCE_RESOLUTIONS``, brute-force oracle, and steps."""
    key = jax.random.key(41)
    oracle = np.stack(
        [_spectrum_on_nodes(setup, key, p, target)[int(variance)] for p in points]
    )
    estimates: list[np.ndarray] = []
    spacings: list[float] = []
    for resolution in CONVERGENCE_RESOLUTIONS:
        refined = _with_resolution(setup, resolution)
        model = _spectrum(
            _catalog(refined, key),
            refined,
            target=None if target is None else uniform_source_model(target),
        )
        estimates.append(
            np.stack(
                [
                    np.asarray(
                        _bin_variance(model, p)
                        if variance
                        else model.spectral_density(p)
                    )
                    for p in points
                ]
            )
        )
        spacings.append(_log_grid_step(refined.waveform))
    return estimates, oracle, spacings


@pytest.mark.integration
@pytest.mark.parametrize("variance", [False, True], ids=["spectrum", "shot-noise"])
def test_rescaled_prediction_matches_waveforms_generated_at_every_node(
    reference_setup: ReferenceSetup, variance: bool
) -> None:
    fiducials = reference_setup.fiducials
    points = [
        fiducials,
        {**fiducials, "H0": 60.0},
        {**fiducials, "xi_0": 1.2, "xi_n": 2.0},
    ]
    estimates, oracle, spacings = _rescaled_ladder_and_oracle(
        reference_setup, None, points, variance=variance
    )

    # Linear interpolation of an f^(-7/3) power law converges at second
    # order in the log-frequency grid spacing.
    assert_converges(estimates, oracle, spacings=spacings, order=2.0)


@pytest.mark.integration
@pytest.mark.parametrize("variance", [False, True], ids=["spectrum", "shot-noise"])
def test_rescaled_prediction_reweights_like_waveforms_generated_at_every_node(
    reference_setup: ReferenceSetup, variance: bool
) -> None:
    target = {**reference_setup.fiducials, **SHIFTED_MASSES}
    estimates, oracle, spacings = _rescaled_ladder_and_oracle(
        reference_setup, target, [target], variance=variance
    )

    # Linear interpolation converges at second order in the log-frequency
    # grid spacing while reweighting intrinsic mass parameters.
    assert_converges(estimates, oracle, spacings=spacings, order=2.0)


@pytest.fixture
def shot_noise_model(reference_setup: ReferenceSetup) -> CatalogBackground:
    """One reference catalog bound to its own proposal."""
    catalog = _catalog(reference_setup, jax.random.key(41))
    return _spectrum(catalog, reference_setup)


@pytest.mark.integration
def test_rescaled_shot_noise_grows_linearly_with_the_hubble_constant(
    reference_setup: ReferenceSetup,
    shot_noise_model: CatalogBackground,
) -> None:
    """The squared kernel goes as :math:`D_H / \\chi^2 \\propto H_0`."""
    hubble_constant = 90.0
    fiducials = reference_setup.fiducials
    model = shot_noise_model
    shifted = np.asarray(_bin_variance(model, {**fiducials, "H0": hubble_constant}))
    ratio = shifted / np.asarray(_bin_variance(model, fiducials))

    assert_close(ratio, np.full(ratio.shape, hubble_constant / fiducials["H0"]))


@pytest.mark.parametrize(("parameter", "exponent"), [("H0", -1.0), ("R0", 1.0)])
def test_spectrum_scales_as_a_power_of_h0_and_the_R0(
    parameter: str, exponent: float
) -> None:
    """``S ~ 1/H0`` and ``S ~ R0``: the exponents the cosmology and kernel imply."""
    spectrum = build_reference_spectrum(
        build_reference_catalog(num_sources=16)
    ).spectral_density
    fiducial = FIDUCIALS[parameter]
    factor = 1.3

    baseline = spectrum(FIDUCIALS)
    scaled = spectrum({**FIDUCIALS, parameter: factor * fiducial})

    assert_close(scaled, factor**exponent * baseline)


def _bound_predictions(
    catalog: ReferenceCatalog,
    setup: ReferenceSetup,
    *,
    minimum_redshift: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The spectrum and shot-noise variance of ``catalog`` at the fiducials."""
    model = _spectrum(catalog, setup, minimum_redshift=minimum_redshift)
    return (
        np.asarray(model.spectral_density(setup.fiducials)),
        np.asarray(_bin_variance(model, setup.fiducials)),
    )


@pytest.mark.integration
@pytest.mark.parametrize("window_edge", [0.5, 1.5])
def test_low_reference_catalog_matches_one_generated_at_the_window_edge(
    reference_setup: ReferenceSetup, window_edge: float
) -> None:
    """Same key, hence same intrinsic draws: only the interpolation differs."""
    key = jax.random.key(41)
    spectrum_ratios: list[np.ndarray] = []
    variance_ratios: list[np.ndarray] = []
    spacings: list[float] = []
    for index, resolution in enumerate(CONVERGENCE_RESOLUTIONS):
        refined = _with_resolution(reference_setup, resolution)
        low = _catalog(refined, key)
        direct = _catalog(refined, key, reference_redshift=window_edge)
        if index == 0:
            for name in INTRINSIC_DENSITY_SITES:
                np.testing.assert_array_equal(
                    low.intrinsic[name], direct.intrinsic[name]
                )
        rescaled = _bound_predictions(low, refined, minimum_redshift=window_edge)
        expected = _bound_predictions(direct, refined, minimum_redshift=window_edge)
        spectrum_ratios.append(rescaled[0] / expected[0])
        variance_ratios.append(rescaled[1] / expected[1])
        spacings.append(_log_grid_step(refined.waveform))

    # Linear interpolation of an f^(-7/3) power law on a log grid converges
    # at second order in the log-frequency grid spacing.
    assert_converges(
        spectrum_ratios,
        np.ones_like(spectrum_ratios[0]),
        spacings=spacings,
        order=2.0,
    )
    assert_converges(
        variance_ratios,
        np.ones_like(variance_ratios[0]),
        spacings=spacings,
        order=2.0,
    )


@pytest.mark.integration
@pytest.mark.parametrize("reference", [0.02, 0.05, 0.1])
def test_reference_catalog_distance_is_at_the_reference_redshift(
    reference_setup: ReferenceSetup, reference: float
) -> None:
    """The distance is the cosmological one at the reference, not at the window edge."""
    catalog = _catalog(
        reference_setup, jax.random.key(41), reference_redshift=reference
    )
    fiducials = reference_setup.fiducials

    expected = luminosity_distance(reference, fiducials["H0"], fiducials["Omega_m"])
    assert catalog.reference_redshift == reference
    assert catalog.reference_distance == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.integration
def test_reference_catalog_distance_carries_the_modified_propagation_ratio(
    reference_setup: ReferenceSetup,
) -> None:
    redshift, xi_0, xi_n = 0.1, 1.2, 2.0
    modified = {**reference_setup.fiducials, "xi_0": xi_0, "xi_n": xi_n}
    catalog = bns_reference_catalog(
        waveform_generator(reference_setup.waveform),
        _samples(reference_setup, jax.random.key(41)),
        modified,
        reference_redshift=redshift,
    )
    plain = luminosity_distance(redshift, modified["H0"], modified["Omega_m"])
    expected = float(plain * np.exp(log_gw_em_ratio(redshift, xi_0, xi_n)))
    assert catalog.reference_distance == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("moment", [1, 2])
def test_face_on_moments_match_independent_inclination_integral(moment: int) -> None:
    cosine, weights = np.polynomial.legendre.leggauss(8)
    relative_power = np.asarray(inclination_factor(np.arccos(cosine))) / float(
        inclination_factor(0.0)
    )
    expected = (INCLINATION_MEAN, INCLINATION_RAW_SECOND_MOMENT)[moment - 1]
    assert np.dot(weights / 2, relative_power**moment) == pytest.approx(expected)


@pytest.mark.integration
@pytest.mark.parametrize("moment", [1, 2])
@pytest.mark.parametrize(
    "approximant", ["AnalyticInspiral", "TaylorF2", "IMRPhenomXAS_NRTidalv3"]
)
def test_face_on_and_mean_inclination_waveforms_give_equivalent_moments(
    reference_setup: ReferenceSetup, moment: int, approximant: str
) -> None:
    waveform = reference_setup.waveform.model_copy(update={"approximant": approximant})
    samples = _samples(reference_setup, jax.random.key(41))
    catalog = _catalog(reference_setup, jax.random.key(41), waveform=waveform)
    effective_inclination = float(np.arccos(np.sqrt(np.sqrt(11.2) - 3.0)))
    columns = {
        **samples,
        "redshift": np.full(reference_setup.num_samples, catalog.reference_redshift),
        "luminosity_distance": np.full(
            reference_setup.num_samples, catalog.reference_distance
        ),
        "inclination": np.full(reference_setup.num_samples, effective_inclination),
    }
    effective = jax.jit(waveform_generator(waveform).intensity)(columns).T
    old_factor = 1.0 if moment == 1 else INCLINATION_SECOND_MOMENT
    new_factor = INCLINATION_MEAN if moment == 1 else INCLINATION_RAW_SECOND_MOMENT
    assert_close(
        new_factor * catalog.intensity**moment,
        old_factor * effective**moment,
    )


@pytest.mark.parametrize("approximant", ["IMRPhenomHM", "IMRPhenomXP"])
def test_reference_conversion_rejects_higher_modes_and_precession(
    reference_setup: ReferenceSetup, approximant: str
) -> None:
    waveform = reference_setup.waveform.model_copy(update={"approximant": approximant})
    with pytest.raises(ValueError, match="dominant-quadrupole"):
        _catalog(reference_setup, jax.random.key(41), waveform=waveform)


@pytest.mark.integration
@pytest.mark.parametrize("shifted", [False, True], ids=["unit", "fixed"])
def test_dense_covariance_matches_physical_inclination_quadrature(
    reference_setup: ReferenceSetup, shifted: bool
) -> None:
    key = jax.random.key(41)
    params = {**reference_setup.fiducials, **(SHIFTED_MASSES if shifted else {})}
    target = params if shifted else None
    _, expected = _spectrum_on_nodes(
        reference_setup, key, params, target, covariance=True
    )
    estimates: list[np.ndarray] = []
    spacings: list[float] = []
    for resolution in CONVERGENCE_RESOLUTIONS:
        refined = _with_resolution(reference_setup, resolution)
        model = _spectrum(
            _catalog(refined, key),
            refined,
            target=None if target is None else uniform_source_model(target),
        )
        estimates.append(_covariance(model, params))
        spacings.append(_log_grid_step(refined.waveform))

    # The reference power uses log-frequency interpolation while the oracle
    # generates each waveform directly, so the residual shrinks at second order
    # in the log-frequency grid spacing.
    assert_converges(estimates, expected, spacings=spacings, order=2.0)


@pytest.mark.parametrize(
    ("minimum", "maximum", "message"),
    [(0.05, 1.0, "below the reference redshift"), (0.5, 0.5, "redshift bounds")],
)
def test_catalog_background_rejects_invalid_integration_bounds(
    minimum: float, maximum: float, message: str
) -> None:
    catalog = ReferenceCatalog(
        frequencies=np.array([20.0, 30.0]),
        intensity=np.ones((2, 6)),
        intrinsic={},
        proposal_log_prob=np.zeros(6),
        reference_redshift=0.1,
        reference_distance=475.0,
    )
    with pytest.raises(ValueError, match=message):
        CatalogBackground(
            catalog,
            rate=MOCK_EVENT_RATE,
            frequencies=np.array([20.0]),
            redshift=GaussLegendre(3, minimum, maximum),
        )
