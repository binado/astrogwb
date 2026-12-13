"""CatalogBackground: fixed importance weights, cached moments and prepared state."""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astrogwb_mock_population import (
    MOCK_EVENT_RATE,
    POPULATION_PARAMS,
    analytic_generator,
    bns_reference_catalog,
    build_reference_spectrum,
    draw_bns_sources,
    uniform_source_model,
)
from tolerances import assert_close

from astrogwb.background import BackgroundPrediction
from astrogwb.background.importance import CatalogBackground, ReferenceCatalog
from astrogwb.background.importance import model as background_module
from astrogwb.background.importance.spectrum import (
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
)
from astrogwb.background.model import _prepare_background
from astrogwb.constants import SECONDS_PER_YEAR
from astrogwb.cosmology import gw_distance_ratio, luminosity_distance
from astrogwb.populations import Population
from astrogwb.rates import GaussLegendre

Z_REF = 0.1
Z_MIN, Z_MAX, NUM_NODES = 0.1, 3.0, 12
PARAMS = {**POPULATION_PARAMS, "xi_0": 1.0, "xi_n": 1.91}
OBSERVATION_TIME = 2.0

#: A narrower target scores draws outside its support, as zero weight.
pytestmark = pytest.mark.filterwarnings("ignore:Out-of-support")


@pytest.fixture(scope="module")
def generator():
    return analytic_generator(10.0, 200.0, 10.0)


def _catalog(generator, num_samples: int = 48) -> ReferenceCatalog:
    samples = draw_bns_sources(POPULATION_PARAMS, jax.random.key(3), num_samples)
    return bns_reference_catalog(
        generator, samples, POPULATION_PARAMS, reference_redshift=Z_REF
    )


@pytest.fixture(scope="module")
def catalog(generator) -> ReferenceCatalog:
    return _catalog(generator)


def _background(
    catalog: ReferenceCatalog, target: Population | None = None
) -> CatalogBackground:
    return build_reference_spectrum(
        catalog,
        frequencies=np.asarray(catalog.frequencies)[1::2],
        target=target,
        num_redshift_nodes=NUM_NODES,
        minimum_redshift=Z_MIN,
        maximum_redshift=Z_MAX,
    )


def _narrow(width: float = 1.0) -> Population:
    return uniform_source_model({**POPULATION_PARAMS, "mass_width": width})


def _weights(catalog: ReferenceCatalog, target: Population) -> np.ndarray:
    log_ratio = target.log_prob(catalog.intrinsic) - jnp.asarray(
        catalog.proposal_log_prob
    )
    return np.asarray(jnp.exp(log_ratio))


def _present(value: jax.Array | None) -> jax.Array:
    assert value is not None
    return value


def _node_moment_shapes(background: object) -> list[tuple[int, ...]]:
    """Shapes of the leaves of a ``(Z, F, F)`` cache, if there is one."""
    return [
        np.shape(leaf)
        for leaf in jax.tree.leaves(background)
        if np.ndim(leaf) == 3
        and np.shape(leaf)[0] == NUM_NODES
        and np.shape(leaf)[1] == np.shape(leaf)[2]
    ]


def _interpolated_intensity(
    catalog: ReferenceCatalog, frequencies: np.ndarray, redshift: float
) -> np.ndarray:
    """Every source's intensity on ``frequencies`` at node ``redshift``, ``(F, N)``."""
    scale = (1.0 + redshift) / (1.0 + Z_REF)
    reference = np.log(np.asarray(catalog.frequencies))
    return scale**4 * np.stack(
        [
            np.interp(np.log(frequencies * scale), reference, column, right=0.0)
            for column in np.asarray(catalog.intensity).T
        ],
        axis=1,
    )


def _node_terms(
    params: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes, quadrature-weighted event rate and squared distance ratio."""
    nodes, weights = GaussLegendre(NUM_NODES, Z_MIN, Z_MAX).nodes_and_weights()
    event_rate = np.asarray(weights * MOCK_EVENT_RATE.differential_rate(nodes, params))
    distance = luminosity_distance(
        nodes, params["H0"], params["Omega_m"]
    ) * gw_distance_ratio(nodes, params)
    reference = luminosity_distance(Z_REF, params["H0"], params["Omega_m"])
    return np.asarray(nodes), event_rate, np.asarray((reference / distance) ** 2)


def _expected_moments(
    catalog: ReferenceCatalog, frequencies: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum and raw second moment from ordinary importance sampling, node by node."""
    weights = np.ones(catalog.num_samples) if weights is None else weights
    nodes, event_rate, ratio = _node_terms(PARAMS)
    spectrum = np.zeros(frequencies.size)
    second = np.zeros((frequencies.size,) * 2)
    for z, rate, q in zip(nodes, event_rate, ratio, strict=True):
        intensity = _interpolated_intensity(catalog, frequencies, z)
        spectrum += INCLINATION_MEAN * rate * q * intensity @ weights / weights.size
        second += (
            INCLINATION_RAW_SECOND_MOMENT
            * rate
            * q**2
            * (intensity * weights)
            @ intensity.T
            / weights.size
        )
    return spectrum, second


def test_a_target_equal_to_the_proposal_gives_the_unit_weight_prediction(
    catalog,
) -> None:
    unit = _background(catalog)(PARAMS, second_moment=True)
    fixed = _background(catalog, uniform_source_model(POPULATION_PARAMS))(
        PARAMS, second_moment=True
    )

    for a, b in zip(jax.tree.leaves(fixed), jax.tree.leaves(unit), strict=True):
        assert_close(a, b)
    assert float(unit.diagnostics["importance_relative_ess"]) == 1.0


def test_a_narrower_uniform_target_zeroes_the_weights_it_excludes(catalog) -> None:
    weights = _weights(catalog, _narrow())

    assert np.any(weights == 0.0)
    assert np.any(weights > 0.0)
    prediction = _background(catalog, _narrow())(PARAMS)
    assert 0.0 < float(prediction.diagnostics["importance_relative_ess"]) < 1.0


@pytest.mark.parametrize("narrow", [False, True], ids=["unit", "fixed"])
def test_moments_are_ordinary_importance_sampling_estimates(catalog, narrow) -> None:
    target = _narrow()
    weights = _weights(catalog, target)
    background = _background(catalog, target if narrow else None)
    spectrum, second = _expected_moments(
        catalog, np.asarray(background.frequencies), weights if narrow else None
    )

    prediction = background(PARAMS, second_moment=True)

    assert_close(prediction.spectral_density, spectrum)
    assert_close(_present(prediction.intensity_second_moment), second)
    if narrow:
        ess = weights.sum() ** 2 / (weights.size * (weights**2).sum())
        assert_close(prediction.diagnostics["importance_relative_ess"], ess)


def test_frequencies_are_the_observed_grid(catalog) -> None:
    background = _background(catalog)

    assert background.frequencies.shape == (np.asarray(catalog.frequencies)[1::2].size,)
    assert_close(background.frequencies, np.asarray(catalog.frequencies)[1::2])


def test_the_unit_weight_path_never_scores_a_density(catalog, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("scored")

    monkeypatch.setattr(Population, "log_prob", fail)
    monkeypatch.setattr(Population, "sample_and_log_prob", fail)

    background = _background(catalog)

    assert background._weights is None
    assert background.prepare(second_moment=True).node_moments is not None


def test_fixed_weights_are_computed_once(catalog, monkeypatch) -> None:
    calls = []
    original = Population.log_prob

    def counted(self, samples):
        calls.append(1)
        return original(self, samples)

    monkeypatch.setattr(Population, "log_prob", counted)
    background = _background(catalog, _narrow())
    predict = jax.jit(lambda b, p: b(p, second_moment=True))

    for h0 in (60.0, 70.0, 80.0):
        predict(background, {**PARAMS, "H0": h0})
        background.spectral_density({**PARAMS, "H0": h0})

    assert len(calls) == 1


def test_preparing_the_first_moment_skips_the_gram_matrix(catalog, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("gram")

    background = _background(catalog, _narrow())
    monkeypatch.setattr(background_module, "_node_moments", fail)

    prepared = background.prepare(second_moment=False)

    assert prepared.node_moments is None
    assert isinstance(prepared(PARAMS), BackgroundPrediction)
    with pytest.raises(ValueError, match="not prepared"):
        prepared(PARAMS, second_moment=True)
    with pytest.raises(AssertionError, match="gram"):
        background.prepare(second_moment=True)


def test_the_prepared_background_is_cached_by_the_preparation_hook(catalog) -> None:
    background = _background(catalog, _narrow())

    prepared = _prepare_background(background, second_moment=True)

    assert _node_moment_shapes(prepared)
    assert_close(
        _present(prepared(PARAMS).intensity_second_moment),
        _present(background(PARAMS, second_moment=True).intensity_second_moment),
    )
    assert not _node_moment_shapes(_prepare_background(background, second_moment=False))


def test_prepared_leaves_do_not_grow_with_the_catalog(generator) -> None:
    def leaf_shapes(num_samples: int) -> list[tuple[int, ...]]:
        catalog = _catalog(generator, num_samples)
        prepared = _background(catalog, _narrow()).prepare(second_moment=True)
        return [np.shape(leaf) for leaf in jax.tree.leaves(prepared)]

    small, large = leaf_shapes(16), leaf_shapes(128)

    assert small == large
    assert not any(128 in shape for shape in large)


def test_the_spectrum_and_second_moment_scale_linearly_with_r0(catalog) -> None:
    background = _background(catalog, _narrow())
    base = background(PARAMS, second_moment=True)
    scaled = background({**PARAMS, "R0": 3.0 * PARAMS["R0"]}, second_moment=True)

    assert_close(scaled.spectral_density, 3.0 * base.spectral_density)
    assert_close(
        _present(scaled.intensity_second_moment),
        3.0 * _present(base.intensity_second_moment),
    )
    assert_close(
        _present(scaled.total_merger_rate), 3.0 * _present(base.total_merger_rate)
    )


@pytest.mark.parametrize("narrow", [False, True], ids=["unit", "fixed"])
def test_projected_cumulants_match_a_direct_per_source_calculation(
    generator, narrow
) -> None:
    catalog = _catalog(generator, 4)
    target = _narrow(1.2)
    weights = _weights(catalog, target) if narrow else np.ones(4)
    background = _background(catalog, target if narrow else None)
    frequencies = np.asarray(background.frequencies)
    projectors = np.random.default_rng(0).uniform(0.5, 1.5, (3, frequencies.size))
    seconds = OBSERVATION_TIME * SECONDS_PER_YEAR
    nodes, event_rate, ratio = _node_terms(PARAMS)

    expected = np.zeros(2)
    for z, rate, q in zip(nodes, event_rate, ratio, strict=True):
        intensity = _interpolated_intensity(catalog, frequencies, z)
        beta = INCLINATION_MEAN * q * (projectors @ intensity) / seconds
        for index, order in enumerate((2, 3)):
            expected[index] += (
                seconds * rate * np.mean(beta**order, axis=0) @ weights / weights.size
            )

    result = background.projected_cumulants(
        PARAMS, projectors, observation_time=OBSERVATION_TIME
    )

    assert_close(result, expected)


def test_second_moment_converges_with_few_nodes_for_a_window_near_zero(
    generator,
) -> None:
    samples = draw_bns_sources(POPULATION_PARAMS, jax.random.key(3), 48)
    catalog = bns_reference_catalog(
        generator, samples, POPULATION_PARAMS, reference_redshift=0.01
    )

    def moment(num_nodes: int) -> np.ndarray:
        background = build_reference_spectrum(
            catalog,
            frequencies=np.asarray(catalog.frequencies)[1::2],
            num_redshift_nodes=num_nodes,
            minimum_redshift=0.01,
            maximum_redshift=20.0,
        )
        result = background(PARAMS, second_moment=True).intensity_second_moment
        assert result is not None
        return np.asarray(result)

    coarse, fine = moment(32), moment(512)

    assert_close(coarse, fine, rtol=1e-2, atol=1e-3 * float(np.max(np.abs(fine))))
