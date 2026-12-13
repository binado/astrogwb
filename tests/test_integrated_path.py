"""The integrated path: population and rate, catalog, background, experiment, inference."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from astrogwb_mock_population import (
    MOCK_EVENT_RATE,
    POPULATION_PARAMS,
    analytic_generator,
    bns_reference_catalog,
    draw_bns_sources,
)
from numpyro.infer.util import log_density
from tolerances import assert_close

from astrogwb.background import ReweightedCatalogBackground
from astrogwb.detector import load_detector
from astrogwb.inference import DenseGaussianExperiment, grid_log_likelihood
from astrogwb.populations import coba
from astrogwb.rates import GaussLegendre

PARAMS = {**POPULATION_PARAMS, "xi_0": 1.0, "xi_n": 1.91}
NETWORK = ("E1", "E2", "E3")


@pytest.fixture(scope="module")
def experiment() -> DenseGaussianExperiment[ReweightedCatalogBackground]:
    generator = analytic_generator(10.0, 200.0, 10.0)
    samples = draw_bns_sources(POPULATION_PARAMS, jax.random.key(3), 48)
    catalog = bns_reference_catalog(
        generator, samples, POPULATION_PARAMS, reference_redshift=0.1
    )
    background = ReweightedCatalogBackground(
        catalog,
        rate=MOCK_EVENT_RATE,
        frequencies=np.asarray(catalog.frequencies)[1::2],
        redshift=GaussLegendre(12, 0.1, 3.0),
        population=coba.bns,
    )
    return DenseGaussianExperiment(
        background,
        {name: load_detector(name) for name in NETWORK},
        observation_time=1.0,
        key=jax.random.key(0),
        num_draws=64,
    )


@pytest.fixture(scope="module")
def observed(
    experiment: DenseGaussianExperiment[ReweightedCatalogBackground],
) -> jax.Array:
    return experiment(PARAMS).sample(jax.random.key(1))


def test_grid_over_a_population_parameter_matches_the_pointwise_log_prob(
    experiment: DenseGaussianExperiment[ReweightedCatalogBackground],
    observed: jax.Array,
) -> None:
    widths = jnp.array([1.5, 1.2])
    fixed = {name: value for name, value in PARAMS.items() if name != "mass_width"}

    grid = grid_log_likelihood(
        experiment, observed, {"mass_width": widths}, fixed=fixed
    )

    assert grid.shape == (2,)
    assert np.all(np.isfinite(grid))
    assert_close(grid[0], experiment(PARAMS).log_prob(observed))


def test_numpyro_model_density_is_the_experiment_log_prob_plus_the_prior(
    experiment: DenseGaussianExperiment[ReweightedCatalogBackground],
    observed: jax.Array,
) -> None:
    def model() -> None:
        width = numpyro.sample("mass_width", dist.Uniform(1.0, 2.0))
        params = {**PARAMS, "mass_width": width}
        prediction = experiment.background(params)
        numpyro.deterministic(
            "diagnostics", prediction.diagnostics["importance_relative_ess"]
        )
        numpyro.sample("observed", experiment.distribution(prediction), obs=observed)

    value = {"mass_width": jnp.asarray(1.5)}
    density, _ = log_density(model, (), {}, value)

    expected = experiment(PARAMS).log_prob(observed) + dist.Uniform(1.0, 2.0).log_prob(
        1.5
    )
    assert_close(density, expected)
    gradient = jax.grad(lambda v: log_density(model, (), {}, v)[0])(value)
    assert np.isfinite(gradient["mass_width"])
