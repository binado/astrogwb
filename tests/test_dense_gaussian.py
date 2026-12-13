"""The catalog model, the Gaussian experiments and what is derived from it.

The catalog-bound tests use the closed-form mock reference catalog of
``astrogwb_mock_population`` on a 12-bin grid and two synthetic detector pairs
whose response draws vary across the band. The constructor tests use the
Einstein Telescope triangle.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from astrogwb_mock_population import (
    FIDUCIALS,
    POPULATION_PARAMS,
    build_reference_catalog,
    build_reference_spectrum,
    uniform_source_model,
)
from jax.tree_util import Partial
from jax.typing import ArrayLike
from tolerances import assert_close

from astrogwb.background import BackgroundPrediction
from astrogwb.background.importance.model import (
    CatalogBackground,
    _interpolation_weights,
)
from astrogwb.background.importance.spectrum import (
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
)
from astrogwb.constants import SECONDS_PER_YEAR
from astrogwb.detector import (
    NORMALIZED_ORF_SCALE,
    Network,
    generalized_overlap_reduction_function,
    load_detector,
    network_pairs,
    pair_response,
)
from astrogwb.detector.response import _isotropic_angles
from astrogwb.inference import (
    DenseGaussianExperiment,
    DiagonalGaussianExperiment,
    grid_log_likelihood,
    grid_log_prior,
)
from astrogwb.inference.gaussian import _Network
from astrogwb.populations import Population
from astrogwb.statistics import (
    background_amplitude_estimate,
    background_amplitude_variance,
    background_amplitude_weights,
)
from astrogwb.utils import gauss_legendre_nodes_weights, stack_pairs, unstack_pairs
from astrogwb.waveform.intensity import QUADRUPOLE_STOKES_WEIGHTS, StokesPair

NUM_PAIRS = 2
NUM_BINS = 12
NUM_DRAWS = 64
OBSERVATION_TIME = 2.0
OFF_FIDUCIAL = {**FIDUCIALS, "H0": 70.0}
PAIRS = (("A", "B"), ("A", "C"))

#: Converts a sampled response moment, inclination included, into the
#: connected overlap, whose inclination scatter the second moment carries.
RESPONSE_TO_CONNECTED = INCLINATION_MEAN**2 / INCLINATION_RAW_SECOND_MOMENT


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def catalog() -> Any:
    return build_reference_catalog(num_sources=16)


@pytest.fixture(scope="module")
def frequencies(catalog: Any) -> np.ndarray:
    return np.asarray(catalog.frequencies)[::4][:NUM_BINS]


@pytest.fixture(scope="module")
def model_factory(
    catalog: Any, frequencies: np.ndarray
) -> Callable[..., CatalogBackground]:
    def build(target: Population | None = None) -> CatalogBackground:
        return build_reference_spectrum(catalog, frequencies=frequencies, target=target)

    return build


@pytest.fixture(scope="module")
def model(model_factory: Callable[..., CatalogBackground]) -> CatalogBackground:
    return model_factory()


@pytest.fixture(scope="module")
def response_draws() -> jax.Array:
    """Seeded per-pair response draws that vary across the band, ``(L, P, F)``."""
    draws = jax.random.gamma(jax.random.key(0), 3.0, (NUM_DRAWS, NUM_PAIRS, NUM_BINS))
    return draws / 3.0


@pytest.fixture(scope="module")
def keyed_draws(response_draws: jax.Array) -> dict[tuple[str, str], jax.Array]:
    return {pair: response_draws[:, index] for index, pair in enumerate(PAIRS)}


@pytest.fixture(scope="module")
def pair_leaves(model: CatalogBackground) -> dict[str, Any]:
    """Scale, ORF and mask of two pairs; the second pair drops every third bin."""
    typical = float(jnp.max(model.spectral_density(FIDUCIALS)))
    rng = np.random.default_rng(0)
    mask = np.ones((NUM_PAIRS, NUM_BINS), dtype=bool)
    mask[1, ::3] = False
    return {
        "scale": rng.uniform(0.05, 0.2, (NUM_PAIRS, NUM_BINS)) * typical,
        "pair_overlap": np.stack(
            [np.linspace(0.9, 0.4, NUM_BINS), np.linspace(-0.3, 0.2, NUM_BINS)]
        ),
        "mask": mask,
        "observation_seconds": OBSERVATION_TIME * SECONDS_PER_YEAR,
        "pairs": PAIRS,
    }


@pytest.fixture(scope="module")
def network(pair_leaves: dict[str, Any]) -> _Network:
    return _Network.from_leaves(**pair_leaves)


@pytest.fixture(scope="module")
def orfs(network: _Network, response_draws: jax.Array) -> dict[StokesPair, jax.Array]:
    """Four generalized ORFs, each the moment of a disjoint quarter of the draws."""
    flat = np.reshape(np.asarray(response_draws, dtype=float), (NUM_DRAWS, -1))
    pairs: tuple[StokesPair, ...] = ("II", "QQ", "UU", "VV")
    return {
        pair: network.restrict(
            RESPONSE_TO_CONNECTED
            * (part.T @ part / NUM_DRAWS).reshape((NUM_PAIRS, NUM_BINS) * 2)
        )
        for pair, part in zip(pairs, np.array_split(flat, 4), strict=True)
    }


@pytest.fixture(scope="module")
def observed(
    model: CatalogBackground, pair_leaves: dict[str, Any], network: _Network
) -> jax.Array:
    """Three realizations about the fiducial mean, on the counted entries, ``(3, D)``."""
    mean = pair_leaves["pair_overlap"] * np.asarray(model.spectral_density(FIDUCIALS))
    noise = np.random.default_rng(1).normal(size=(3, NUM_PAIRS, NUM_BINS))
    return network.compress(mean * 1.05 + noise * pair_leaves["scale"])


@pytest.fixture(scope="module")
def experiment(
    model: CatalogBackground,
    network: _Network,
    orfs: dict[StokesPair, jax.Array],
) -> DenseGaussianExperiment[CatalogBackground]:
    return DenseGaussianExperiment._from_network(model, network, orfs)


@pytest.fixture(scope="module")
def diagonal_experiment(
    model: CatalogBackground, network: _Network
) -> DiagonalGaussianExperiment[CatalogBackground]:
    return DiagonalGaussianExperiment._from_network(model, network)


# --------------------------------------------------------------------------- #
# _interpolation_weights and the intensity second moment
# --------------------------------------------------------------------------- #
def test_interpolation_weights_reproduce_jnp_interp_inside_and_outside_the_grid() -> (
    None
):
    reference = jnp.array([0.0, 1.0, 2.5, 4.0])
    query = jnp.array([-1.0, 0.0, 0.3, 1.0, 3.9, 4.0, 4.5])
    values = jax.random.normal(jax.random.key(3), (4,))
    index, weights = _interpolation_weights(query, reference)

    rows = jnp.stack([index, index + 1], axis=1)
    assert_close(
        jnp.sum(weights * values[rows], axis=1),
        jnp.interp(query, reference, values, right=0.0),
    )


def _second_moment(
    model: CatalogBackground, params: Mapping[str, ArrayLike]
) -> jax.Array:
    moment = model(params, second_moment=True).intensity_second_moment
    assert moment is not None
    return moment


def test_second_moment_with_reweighted_masses_matches_the_held_moment_at_the_fiducials(
    model_factory: Callable[..., CatalogBackground],
) -> None:
    """At the fiducials every weight is one, so both paths are the same moment."""
    held = model_factory()
    weighted = model_factory(target=uniform_source_model(POPULATION_PARAMS))

    assert_close(
        _second_moment(weighted, FIDUCIALS),
        _second_moment(held, FIDUCIALS),
    )


def test_second_moment_is_symmetric_positive_semidefinite(
    model: CatalogBackground,
) -> None:
    moment = np.asarray(_second_moment(model, OFF_FIDUCIAL))
    eigenvalues = np.linalg.eigvalsh(moment)

    assert_close(moment, moment.T)
    assert eigenvalues.min() >= -1e-10 * eigenvalues.max()


# --------------------------------------------------------------------------- #
# The network
# --------------------------------------------------------------------------- #
def test_network_from_leaves_keeps_only_the_counted_entries(
    network: _Network, pair_leaves: dict[str, Any]
) -> None:
    assert network.scale.shape == (int(pair_leaves["mask"].sum()),)


def test_network_restrict_keeps_the_counted_block(
    network: _Network, pair_leaves: dict[str, Any]
) -> None:
    size = NUM_PAIRS * NUM_BINS
    values = np.arange(size * size, dtype=float).reshape((NUM_PAIRS, NUM_BINS) * 2)
    restricted = network.restrict(values)
    keep = np.flatnonzero(pair_leaves["mask"])

    assert restricted.shape == (keep.size,) * 2
    flat = values.reshape(size, size)
    np.testing.assert_array_equal(restricted[0, -1], flat[keep[0], keep[-1]])
    np.testing.assert_array_equal(restricted, flat[np.ix_(keep, keep)])


def test_network_from_leaves_drops_entries_with_infinite_noise(
    pair_leaves: dict[str, Any],
) -> None:
    scale = np.array(pair_leaves["scale"])
    scale[0, :3] = np.inf
    leaves: dict[str, Any] = {**pair_leaves, "scale": scale, "mask": None}
    network = _Network.from_leaves(**leaves)

    assert network.scale.shape == (NUM_PAIRS * NUM_BINS - 3,)


# --------------------------------------------------------------------------- #
# The experiments' laws
# --------------------------------------------------------------------------- #
def _covariance(law: dist.MultivariateNormal) -> jax.Array:
    return jnp.asarray(law.covariance_matrix)


def test_dense_law_is_the_multivariate_normal_with_the_catalog_covariance(
    experiment: DenseGaussianExperiment[CatalogBackground],
    network: _Network,
    observed: jax.Array,
) -> None:
    prediction = experiment.background(OFF_FIDUCIAL)
    moment = prediction.intensity_second_moment
    assert moment is not None
    seconds = OBSERVATION_TIME * SECONDS_PER_YEAR
    covariance = moment[network.bins][
        :, network.bins
    ] * experiment.connected_overlap / seconds + jnp.diag(network.scale**2)
    mean = network.pair_overlap * prediction.spectral_density[network.bins]

    law = experiment(OFF_FIDUCIAL)

    assert isinstance(law, dist.MultivariateNormal)
    assert_close(
        law.log_prob(observed),
        dist.MultivariateNormal(mean, covariance).log_prob(observed),
    )
    assert_close(_covariance(law), covariance)


def test_diagonal_law_is_the_independent_normal(
    diagonal_experiment: DiagonalGaussianExperiment[CatalogBackground],
    network: _Network,
    observed: jax.Array,
) -> None:
    mean = (
        network.pair_overlap
        * diagonal_experiment.background(OFF_FIDUCIAL).spectral_density[network.bins]
    )
    law = diagonal_experiment(OFF_FIDUCIAL)

    assert law.event_shape == mean.shape
    assert_close(
        law.log_prob(observed),
        jnp.sum(dist.Normal(mean, network.scale).log_prob(observed), axis=-1),
    )


def test_experiment_call_is_the_distribution_of_the_background(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    prediction = experiment.background(OFF_FIDUCIAL)

    assert_close(
        experiment(OFF_FIDUCIAL).log_prob(observed),
        experiment.distribution(prediction).log_prob(observed),
    )


def test_dense_score_matches_the_direct_gaussian_calculation(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    law = experiment(OFF_FIDUCIAL)
    covariance = np.asarray(_covariance(law))
    residual = np.asarray(observed - law.mean)
    chi_squared = np.einsum(
        "ni,ij,nj->n", residual, np.linalg.inv(covariance), residual
    )
    expected = -0.5 * (
        chi_squared
        + np.linalg.slogdet(covariance)[1]
        + covariance.shape[0] * np.log(2.0 * np.pi)
    )

    assert_close(law.log_prob(observed), expected)


def test_dense_scoring_does_not_need_a_merger_rate(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    prediction = experiment.background(OFF_FIDUCIAL)._replace(total_merger_rate=None)

    assert bool(
        jnp.all(jnp.isfinite(experiment.distribution(prediction).log_prob(observed)))
    )
    with pytest.raises(ValueError, match="merger rate"):
        experiment.covariance_components(prediction)


def test_law_scores_each_realization_against_one_factor(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    law = experiment(OFF_FIDUCIAL)
    together = law.log_prob(observed)

    assert together.shape == (observed.shape[0],)
    assert_close(together, jnp.stack([law.log_prob(row) for row in observed]))


def test_law_samples_have_the_mean_and_covariance(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    law = experiment(OFF_FIDUCIAL)
    draws = law.sample(jax.random.key(0), (200_000,))
    scale = jnp.sqrt(jnp.diag(_covariance(law)))

    assert draws.shape == (200_000, law.mean.shape[0])
    np.testing.assert_allclose((draws.mean(0) - law.mean) / scale, 0.0, atol=0.02)
    sample_covariance = jnp.cov(draws.T)
    np.testing.assert_allclose(
        sample_covariance / jnp.outer(scale, scale),
        _covariance(law) / jnp.outer(scale, scale),
        atol=0.03,
    )


def test_dense_law_is_jittable_vmappable_and_differentiable(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    def score(h0: jax.Array) -> jax.Array:
        return experiment({**FIDUCIALS, "H0": h0}).log_prob(observed[0])

    h0 = jnp.array([65.0, 70.0])
    value, gradient = jax.jit(jax.vmap(jax.value_and_grad(score)))(h0)
    step = 1e-5

    assert_close(value, jnp.stack([score(h) for h in h0]))
    assert_close(
        gradient,
        (jax.vmap(score)(h0 + step) - jax.vmap(score)(h0 - step)) / (2 * step),
        rtol=1e-4,
    )


def test_numpyro_observation_site_contributes_the_direct_score(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    def model(obs: jax.Array | None = None) -> None:
        h0 = numpyro.sample("H0", dist.Uniform(60.0, 80.0))
        prediction = experiment.background({**FIDUCIALS, "H0": h0})
        assert prediction.total_merger_rate is not None
        numpyro.deterministic("total_merger_rate", prediction.total_merger_rate)
        numpyro.sample("cross_power", experiment.distribution(prediction), obs=obs)

    values: dict[str, ArrayLike] = {"H0": jnp.asarray(70.0)}
    trace = numpyro.handlers.trace(numpyro.handlers.condition(model, values)).get_trace(
        observed[0]
    )
    site = trace["cross_power"]
    direct = experiment({**FIDUCIALS, "H0": 70.0}).log_prob(observed[0])
    joint, _ = numpyro.infer.util.log_density(model, (observed[0],), {}, values)

    assert_close(site["fn"].log_prob(site["value"]), direct)
    assert_close(joint, dist.Uniform(60.0, 80.0).log_prob(70.0) + direct)
    assert "total_merger_rate" in trace

    predictive = numpyro.infer.Predictive(
        model, posterior_samples={"H0": jnp.array([65.0, 70.0, 75.0])}
    )
    assert predictive(jax.random.key(1))["cross_power"].shape == (3, observed.shape[-1])


def test_covariance_is_the_sum_of_its_components(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    prediction = experiment.background(OFF_FIDUCIAL)
    components = experiment.covariance_components(prediction)

    assert_close(_covariance(experiment(OFF_FIDUCIAL)), sum(components.values()))


def test_covariance_count_term_is_the_template_over_the_expected_count(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    r"""The count term is rank one along the mean, scaled by :math:`1/(\mathcal R T)`."""
    prediction = experiment.background(OFF_FIDUCIAL)
    count = experiment.covariance_components(prediction)["count"]
    mean = experiment(OFF_FIDUCIAL).mean
    assert prediction.total_merger_rate is not None
    expected_count = (
        float(prediction.total_merger_rate) * OBSERVATION_TIME * SECONDS_PER_YEAR
    )

    assert float(mean @ count @ mean / (mean @ mean) ** 2) == pytest.approx(
        1.0 / expected_count, rel=1e-10
    )
    assert int(jnp.linalg.matrix_rank(count)) == 1


def test_pack_and_unpack_round_trip_with_nan_in_masked_bins(
    network: _Network,
    model: CatalogBackground,
    pair_leaves: dict[str, Any],
    observed: jax.Array,
) -> None:
    experiment = DiagonalGaussianExperiment._from_network(model, network)
    unpacked = experiment.unpack(observed)

    assert set(unpacked) == set(PAIRS)
    assert all(
        values.shape == (observed.shape[0], NUM_BINS) for values in unpacked.values()
    )
    assert bool(jnp.all(jnp.isnan(unpacked[PAIRS[1]][:, ::3])))
    assert_close(experiment.pack(unpacked), observed)
    assert_close(experiment.pack(experiment.unpack(observed[0])), observed[0])


def test_pack_ignores_the_data_at_masked_entries(
    experiment: DenseGaussianExperiment[CatalogBackground],
    pair_leaves: dict[str, Any],
) -> None:
    data = np.ones((NUM_PAIRS, NUM_BINS))
    perturbed = np.where(pair_leaves["mask"], data, 1e30)

    np.testing.assert_array_equal(
        experiment.pack(unstack_pairs(data, PAIRS)),
        experiment.pack(unstack_pairs(perturbed, PAIRS)),
    )


def test_experiment_of_a_model_on_another_grid_raises(
    catalog: Any,
    network: _Network,
    orfs: dict[StokesPair, jax.Array],
) -> None:
    other = build_reference_spectrum(
        catalog, frequencies=np.asarray(catalog.frequencies)[: NUM_BINS + 1]
    )
    experiment = DenseGaussianExperiment._from_network(other, network, orfs)

    with pytest.raises(ValueError, match="frequency grid"):
        experiment(FIDUCIALS)


def test_dense_experiment_of_a_mean_only_model_raises(
    network: _Network, orfs: dict[StokesPair, jax.Array], model: CatalogBackground
) -> None:
    def mean_only(
        params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        return BackgroundPrediction(model.spectral_density(params), None, None, {})

    experiment = DenseGaussianExperiment._from_network(
        Partial(mean_only), network, orfs
    )

    with pytest.raises(ValueError, match="second moment"):
        experiment(FIDUCIALS)


# --------------------------------------------------------------------------- #
# The public constructor, on the ET triangle
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def triangle() -> Network:
    return {name: load_detector(name) for name in ("E1", "E2", "E3")}


@pytest.fixture(scope="module")
def triangle_data(
    model: CatalogBackground, frequencies: np.ndarray, triangle: Network
) -> dict[tuple[str, str], np.ndarray]:
    """One realization per sorted pair, a little above the fiducial spectrum."""
    spectrum = np.asarray(model.spectral_density(FIDUCIALS))
    rng = np.random.default_rng(2)
    return {
        pair: spectrum * (1.0 + 0.1 * rng.normal(size=frequencies.size))
        for pair in network_pairs(triangle)
    }


def _triangle_experiment(
    model: CatalogBackground,
    detectors: Network,
    kind: type[
        DiagonalGaussianExperiment[CatalogBackground]
        | DenseGaussianExperiment[CatalogBackground]
    ] = DiagonalGaussianExperiment,
    **settings: Any,
) -> Any:
    return kind(model, detectors, observation_time=OBSERVATION_TIME, **settings)


def test_constructor_does_not_depend_on_the_detector_order(
    model: CatalogBackground,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
) -> None:
    forward = _triangle_experiment(model, triangle)
    backward = _triangle_experiment(model, dict(reversed(tuple(triangle.items()))))

    assert_close(
        forward(OFF_FIDUCIAL).log_prob(forward.pack(triangle_data)),
        backward(OFF_FIDUCIAL).log_prob(backward.pack(triangle_data)),
    )


@pytest.mark.parametrize(
    "rekey",
    [
        lambda data: dict(list(data.items())[1:]),
        lambda data: {**data, ("E1", "E4"): next(iter(data.values()))},
        lambda data: {(b, a): value for (a, b), value in data.items()},
    ],
    ids=["missing", "extra", "unsorted"],
)
def test_pack_with_mismatched_pair_keys_raises(
    model: CatalogBackground,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
    rekey: Callable[[dict[Any, Any]], dict[Any, Any]],
) -> None:
    with pytest.raises(ValueError, match="sorted detector pair"):
        _triangle_experiment(model, triangle).pack(rekey(triangle_data))


def test_constructor_mask_drops_the_masked_bins(
    model: CatalogBackground,
    frequencies: np.ndarray,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
) -> None:
    mask = {pair: np.arange(frequencies.size) % 2 == 0 for pair in triangle_data}
    full = _triangle_experiment(model, triangle)
    masked = _triangle_experiment(model, triangle, mask=mask)

    assert masked.pack(triangle_data).shape[-1] < full.pack(triangle_data).shape[-1]


def test_constructor_with_shot_noise_gives_a_finite_log_prob(
    model: CatalogBackground,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
) -> None:
    experiment = _triangle_experiment(
        model, triangle, DenseGaussianExperiment, num_draws=256
    )

    assert bool(
        jnp.isfinite(experiment(OFF_FIDUCIAL).log_prob(experiment.pack(triangle_data)))
    )


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
def test_constructor_with_passed_orfs_matches_the_sky_draws(
    model: CatalogBackground,
    frequencies: np.ndarray,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
    masked: bool,
) -> None:
    key = jax.random.key(3)
    settings: dict[str, Any] = {}
    if masked:
        settings["mask"] = {
            pair: np.arange(frequencies.size) % 3 != 0 for pair in triangle_data
        }
    drawn = _triangle_experiment(
        model, triangle, DenseGaussianExperiment, key=key, num_draws=64, **settings
    )
    orfs = generalized_overlap_reduction_function(key, 64, frequencies, triangle)
    passed = _triangle_experiment(
        model, triangle, DenseGaussianExperiment, generalized_orfs=orfs, **settings
    )
    observed = drawn.pack(triangle_data)

    assert_close(_covariance(passed(OFF_FIDUCIAL)), _covariance(drawn(OFF_FIDUCIAL)))
    assert_close(
        passed(OFF_FIDUCIAL).log_prob(observed), drawn(OFF_FIDUCIAL).log_prob(observed)
    )


@pytest.mark.parametrize("setting", [{"num_draws": 8}, {"key": jax.random.key(1)}])
def test_constructor_with_passed_orfs_and_sky_draw_settings_raises(
    model: CatalogBackground,
    frequencies: np.ndarray,
    triangle: Network,
    setting: dict[str, Any],
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(0), 8, frequencies, triangle
    )

    with pytest.raises(ValueError, match="do not pass them"):
        _triangle_experiment(
            model, triangle, DenseGaussianExperiment, generalized_orfs=orfs, **setting
        )


def test_constructor_with_orfs_of_another_grid_raises(
    model: CatalogBackground, frequencies: np.ndarray, triangle: Network
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(0), 8, frequencies[:-1], triangle
    )

    with pytest.raises(ValueError, match="for this network and frequency grid"):
        _triangle_experiment(
            model, triangle, DenseGaussianExperiment, generalized_orfs=orfs
        )


def test_constructor_mask_and_pairs_describe_the_packed_axis(
    model: CatalogBackground,
    frequencies: np.ndarray,
    triangle: Network,
    triangle_data: dict[tuple[str, str], np.ndarray],
) -> None:
    mask = {pair: np.arange(frequencies.size) % 3 != 0 for pair in triangle_data}
    experiment = _triangle_experiment(model, triangle, mask=mask)
    stacked = stack_pairs(triangle_data, experiment.pairs)

    assert experiment.pairs == tuple(network_pairs(triangle))
    assert_close(experiment.frequencies, frequencies)
    assert experiment.mask.shape == stacked.shape
    assert np.array_equal(
        experiment.mask, np.asarray(stack_pairs(mask, experiment.pairs))
    )
    assert_close(experiment.pack(triangle_data), stacked[..., experiment.mask])


def test_constructor_covariance_is_the_sum_of_its_components(
    model: CatalogBackground, triangle: Network
) -> None:
    experiment = _triangle_experiment(
        model, triangle, DenseGaussianExperiment, num_draws=256
    )
    prediction = experiment.background(OFF_FIDUCIAL)

    assert_close(
        sum(experiment.covariance_components(prediction).values()),
        _covariance(experiment(OFF_FIDUCIAL)),
    )


def test_dense_constructor_missing_weighted_orf_raises(
    model: CatalogBackground, frequencies: np.ndarray, triangle: Network
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(0), 8, frequencies, triangle, components=("II", "QQ", "UU")
    )

    with pytest.raises(ValueError, match=r"missing \['VV'\]"):
        _triangle_experiment(
            model, triangle, DenseGaussianExperiment, generalized_orfs=orfs
        )


def test_dense_constructor_drops_unweighted_orfs(
    model: CatalogBackground, frequencies: np.ndarray, triangle: Network
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(0),
        8,
        frequencies,
        triangle,
        components=("II", "IV", "VI", "VV", "QQ", "UU"),
    )
    experiment = _triangle_experiment(
        model, triangle, DenseGaussianExperiment, generalized_orfs=orfs
    )
    size = int(experiment.mask.sum())

    assert set(experiment.masked_generalized_orfs) == {"II", "QQ", "UU", "VV"}
    assert all(
        values.shape == (size, size)
        for values in experiment.masked_generalized_orfs.values()
    )


# --------------------------------------------------------------------------- #
# generalized_overlap_reduction_function
# --------------------------------------------------------------------------- #
RESPONSE_FREQUENCIES = np.array([5.0, 30.0, 300.0])

#: Uniform polarization angles on [0, pi), exact for the products of two pair
#: responses, whose harmonics stop at 8 psi.
NUM_POLARIZATION_NODES = 8


def test_generalized_orfs_do_not_depend_on_the_chunk_size(
    triangle: Network,
) -> None:
    key = jax.random.key(4)
    whole = generalized_overlap_reduction_function(
        key, 50, RESPONSE_FREQUENCIES, triangle, chunk_size=64
    )
    chunked = generalized_overlap_reduction_function(
        key, 50, RESPONSE_FREQUENCIES, triangle, chunk_size=7
    )

    for pair, values in whole.items():
        assert_close(chunked[pair], values)


@pytest.mark.parametrize("pair", ["II", "QQ", "UU", "VV"])
def test_generalized_orf_diagonal_component_is_symmetric_positive_semidefinite(
    triangle: Network, pair: StokesPair
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(5), 200, RESPONSE_FREQUENCIES, triangle
    )
    matrix = np.reshape(
        np.asarray(orfs[pair], dtype=float), (3 * RESPONSE_FREQUENCIES.size,) * 2
    )
    eigenvalues = np.linalg.eigvalsh(matrix)

    assert orfs[pair].shape == (3, RESPONSE_FREQUENCIES.size) * 2
    np.testing.assert_array_equal(matrix, matrix.T)
    assert eigenvalues.min() >= -1e-12 * eigenvalues.max()


def test_generalized_orf_vi_is_iv_with_the_pairs_swapped(
    triangle: Network,
) -> None:
    orfs = generalized_overlap_reduction_function(
        jax.random.key(6), 50, RESPONSE_FREQUENCIES, triangle, components=("IV", "VI")
    )

    assert_close(orfs["VI"], jnp.transpose(orfs["IV"], (2, 3, 0, 1)))


def test_quadrupole_combination_is_the_source_averaged_response_moment(
    triangle: Network,
) -> None:
    r"""The per-source ORF moment, inclination and polarization integrated exactly.

    At the same sky draws, the quadrupole's combination of the generalized
    ORFs is the second moment of the per-source ORF over a uniform
    :math:`\cos\iota` and polarization angle; the inclination scatter
    :math:`c_\iota / (2/5)^2` the moment carries is the intensity second
    moment's, so it is divided out.
    """
    key, num_draws = jax.random.key(7), 40
    right_ascension, declination, _, _ = _isotropic_angles(key, num_draws)
    nodes, weights = gauss_legendre_nodes_weights(-1.0, 1.0, 8)
    polarization = (
        jnp.arange(NUM_POLARIZATION_NODES)[:, None]
        * jnp.pi
        / NUM_POLARIZATION_NODES
        * jnp.ones(num_draws)
    )
    responses = jax.vmap(
        lambda cosine: pair_response(
            RESPONSE_FREQUENCIES,
            triangle,
            right_ascension,
            declination,
            polarization,
            cosine,
        )
    )(jnp.asarray(nodes))
    flat = jnp.reshape(responses, (len(nodes), -1, 3 * RESPONSE_FREQUENCIES.size))
    moment = jnp.einsum("n,nli,nlj->ij", jnp.asarray(weights) / 2.0, flat, flat)
    orfs = generalized_overlap_reduction_function(
        key, num_draws, RESPONSE_FREQUENCIES, triangle
    )
    combined = sum(QUADRUPOLE_STOKES_WEIGHTS[pair] * orfs[pair] for pair in orfs)

    assert_close(
        NORMALIZED_ORF_SCALE**2 * np.reshape(np.asarray(combined), moment.shape),
        RESPONSE_TO_CONNECTED * moment / (num_draws * NUM_POLARIZATION_NODES),
    )


# --------------------------------------------------------------------------- #
# The grid
# --------------------------------------------------------------------------- #
GRIDS = {"H0": jnp.array([60.0, 67.66, 75.0]), "Omega_m": jnp.array([0.28, 0.32])}


def _delegate(
    model: CatalogBackground, params: Mapping[str, ArrayLike], *, second_moment: bool
) -> BackgroundPrediction:
    return model(params, second_moment=second_moment)


def test_grid_log_likelihood_matches_the_pointwise_score(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}
    grid = grid_log_likelihood(experiment, observed, GRIDS, fixed=fixed)
    pointwise = [
        [
            experiment(
                {**FIDUCIALS, "H0": h0, "Omega_m": omega_m, "xi_0": 1.0}
            ).log_prob(observed)
            for omega_m in GRIDS["Omega_m"]
        ]
        for h0 in GRIDS["H0"]
    ]

    assert grid.shape == (3, 2, observed.shape[0])
    assert_close(grid, jnp.asarray(pointwise))


def test_grid_log_likelihood_of_a_diagonal_experiment_matches_the_pointwise_score(
    diagonal_experiment: DiagonalGaussianExperiment[CatalogBackground],
    observed: jax.Array,
) -> None:
    grids = {"H0": GRIDS["H0"]}
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in grids}
    grid = grid_log_likelihood(diagonal_experiment, observed, grids, fixed=fixed)
    pointwise = [
        diagonal_experiment({**FIDUCIALS, "H0": h0}).log_prob(observed)
        for h0 in grids["H0"]
    ]

    assert_close(grid, jnp.stack(pointwise))


def test_grid_log_likelihood_of_a_partial_model_matches_the_model(
    experiment: DenseGaussianExperiment[CatalogBackground],
    network: _Network,
    observed: jax.Array,
) -> None:
    partial = DenseGaussianExperiment._from_network(
        Partial(_delegate, experiment.background.background),
        network,
        experiment.masked_generalized_orfs,
    )
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}

    assert_close(
        grid_log_likelihood(partial, observed, GRIDS, fixed=fixed),
        grid_log_likelihood(experiment, observed, GRIDS, fixed=fixed),
    )


def test_grid_log_likelihood_follows_the_order_of_the_grids(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}
    swapped = dict(reversed(GRIDS.items()))

    grid = grid_log_likelihood(experiment, observed, GRIDS, fixed=fixed)
    transposed = grid_log_likelihood(experiment, observed, swapped, fixed=fixed)

    assert transposed.shape == (2, 3, observed.shape[0])
    assert_close(transposed, jnp.swapaxes(grid, 0, 1))


@pytest.mark.parametrize("chunk_size", [1, 4, 6, 100])
def test_grid_log_likelihood_does_not_depend_on_the_chunk_size(
    experiment: DenseGaussianExperiment[CatalogBackground],
    observed: jax.Array,
    chunk_size: int,
) -> None:
    # Six grid points: 4 leaves a remainder chunk and 100 exceeds the grid.
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}

    assert_close(
        grid_log_likelihood(
            experiment, observed, GRIDS, fixed=fixed, chunk_size=chunk_size
        ),
        grid_log_likelihood(experiment, observed, GRIDS, fixed=fixed, chunk_size=2),
    )


def test_grid_log_likelihood_keeps_the_batch_axes_of_the_observations(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}
    batch = jnp.stack([observed, 2.0 * observed])

    grid = grid_log_likelihood(experiment, batch, GRIDS, fixed=fixed)

    assert grid.shape == (3, 2, 2, observed.shape[0])
    assert_close(
        grid[:, :, 1],
        grid_log_likelihood(experiment, 2.0 * observed, GRIDS, fixed=fixed),
    )


def test_grid_log_likelihood_of_a_single_observation_has_only_grid_axes(
    experiment: DenseGaussianExperiment[CatalogBackground], observed: jax.Array
) -> None:
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in GRIDS}

    grid = grid_log_likelihood(experiment, observed[0], GRIDS, fixed=fixed)

    assert grid.shape == (3, 2)


def test_grid_log_likelihood_compiles_once_for_data_of_the_same_shape(
    experiment: DenseGaussianExperiment[CatalogBackground],
    observed: jax.Array,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traces: list[None] = []
    distribution = DenseGaussianExperiment.distribution

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        traces.append(None)
        return distribution(self, *args, **kwargs)

    monkeypatch.setattr(DenseGaussianExperiment, "distribution", counted)
    # A grid length no other test uses, so the first call compiles here.
    grids = {"H0": jnp.linspace(62.0, 72.0, 5)}
    fixed = {name: value for name, value in FIDUCIALS.items() if name not in grids}
    results = [
        grid_log_likelihood(experiment, data, grids, fixed=fixed)
        for data in (observed, 2.0 * observed)
    ]

    assert len(traces) == 1
    assert not np.allclose(results[0], results[1], rtol=1e-6, atol=0.0)


def test_grid_log_prior_outside_the_support_is_negative_infinite() -> None:
    priors = {
        # Explicit: numpyro only validates by default from 0.22.
        "H0": dist.Uniform(65.0, 80.0, validate_args=True),
        "Omega_m": dist.Normal(0.3, 0.01, validate_args=True),
    }

    with pytest.warns(UserWarning, match="Out-of-support"):
        prior = grid_log_prior(priors, GRIDS)

    assert prior.shape == (3, 2)
    assert bool(jnp.all(jnp.isneginf(prior[0])))
    assert bool(jnp.all(jnp.isfinite(prior[1:])))


# --------------------------------------------------------------------------- #
# The amplitude statistic
# --------------------------------------------------------------------------- #
def test_amplitude_weights_have_unit_response_to_the_template(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    weights = background_amplitude_weights(experiment, OFF_FIDUCIAL)

    assert float(weights @ experiment(OFF_FIDUCIAL).mean) == pytest.approx(
        1.0, rel=1e-12
    )


def test_amplitude_of_a_rescaled_template_is_the_scale(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    weights = background_amplitude_weights(experiment, OFF_FIDUCIAL)
    observed = jnp.array([0.5, 1.3])[:, None] * experiment(OFF_FIDUCIAL).mean

    assert_close(background_amplitude_estimate(weights, observed), [0.5, 1.3])


def test_amplitude_variance_without_shot_noise_is_the_inverse_squared_snr(
    diagonal_experiment: DiagonalGaussianExperiment[CatalogBackground],
    network: _Network,
) -> None:
    mean = diagonal_experiment(OFF_FIDUCIAL).mean
    squared_snr = jnp.sum((mean / network.scale) ** 2)
    weights = background_amplitude_weights(diagonal_experiment, OFF_FIDUCIAL)

    assert float(
        background_amplitude_variance(weights, jnp.diag(network.scale**2))
    ) == pytest.approx(float(1.0 / squared_snr), rel=1e-12)


def test_amplitude_variance_is_the_inverse_fisher_information(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    law = experiment(OFF_FIDUCIAL)
    weights = background_amplitude_weights(experiment, OFF_FIDUCIAL)
    covariance = _covariance(law)

    assert float(background_amplitude_variance(weights, covariance)) == pytest.approx(
        float(1.0 / (law.mean @ jnp.linalg.solve(covariance, law.mean))), rel=1e-8
    )


def test_amplitude_variance_of_the_components_sums_to_the_total(
    experiment: DenseGaussianExperiment[CatalogBackground],
) -> None:
    weights = background_amplitude_weights(experiment, OFF_FIDUCIAL)
    components = experiment.covariance_components(experiment.background(OFF_FIDUCIAL))
    budget = {
        name: background_amplitude_variance(weights, covariance)
        for name, covariance in components.items()
    }

    assert set(budget) == {"detector", "count", "intensity", "linear", "circular"}
    assert float(sum(budget.values())) == pytest.approx(
        float(
            background_amplitude_variance(
                weights, _covariance(experiment(OFF_FIDUCIAL))
            )
        ),
        rel=1e-10,
    )


def test_amplitude_weights_are_the_direct_small_matrix_solution(
    experiment: DenseGaussianExperiment[CatalogBackground],
    diagonal_experiment: DiagonalGaussianExperiment[CatalogBackground],
) -> None:
    for exp in (experiment, diagonal_experiment):
        law = exp(OFF_FIDUCIAL)
        mean = np.asarray(law.mean)
        covariance = np.asarray(
            law.covariance_matrix
            if isinstance(law, dist.MultivariateNormal)
            else np.diag(np.asarray(law.variance))
        )
        direct = np.linalg.solve(covariance, mean)
        direct /= mean @ direct

        weights = background_amplitude_weights(exp, OFF_FIDUCIAL)

        assert_close(weights, direct)
        assert float(weights @ mean) == pytest.approx(1.0, rel=1e-12)
        assert float(
            background_amplitude_variance(weights, covariance)
        ) == pytest.approx(
            1.0 / float(mean @ np.linalg.solve(covariance, mean)), rel=1e-8
        )
