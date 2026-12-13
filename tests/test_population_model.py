"""Tests for bound populations and the ``@population`` decorator."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from jax.typing import ArrayLike
from numpyro import handlers
from tolerances import assert_close

from astrogwb.distributions import MaxOfTwoUniformsDistribution
from astrogwb.populations import Population, coba, population
from astrogwb.populations._handlers import Sampling

UNIFORM = {"minimum_mass": 1.0, "mass_width": 1.5}
GAUSSIAN = {"mass_mean": 1.33, "mass_sigma": 0.09}
MASSES = ("source_frame_mass_1", "source_frame_mass_2")
FAMILIES: dict[str, dict[str, float]] = {"uniform": UNIFORM, "gaussian": GAUSSIAN}


@population
def ordered_masses(params: Mapping[str, ArrayLike]) -> None:
    low, width = params["minimum_mass"], params["mass_width"]
    m1 = numpyro.sample(
        "source_frame_mass_1",
        MaxOfTwoUniformsDistribution(low, width, validate_args=True),
    )
    m2 = numpyro.sample(
        "source_frame_mass_2", dist.Uniform(low, m1, validate_args=True)
    )
    numpyro.deterministic("mass_ratio", m2 / m1)


@population
def without_icdf(params: Mapping[str, ArrayLike]) -> None:
    numpyro.sample("x", dist.Poisson(params["rate"]))


def ordered_pair_log_prob(family: str, masses: Mapping[str, jax.Array]) -> jax.Array:
    """Analytic density of two i.i.d. components restricted to ``m1 >= m2``."""
    if family == "uniform":
        return jnp.full_like(
            masses[MASSES[0]], jnp.log(2.0) - 2.0 * jnp.log(UNIFORM["mass_width"])
        )
    component = dist.Normal(GAUSSIAN["mass_mean"], GAUSSIAN["mass_sigma"])
    return (
        jnp.log(2.0)
        + component.log_prob(masses[MASSES[0]])
        + component.log_prob(masses[MASSES[1]])
    )


def test_decorator_binds_parameters_and_keeps_the_wrapped_function() -> None:
    bound = ordered_masses(UNIFORM)

    assert isinstance(bound, Population)
    assert bound.model is inspect.unwrap(ordered_masses)
    assert bound.params == UNIFORM
    assert Population(inspect.unwrap(ordered_masses), UNIFORM).params == UNIFORM


def test_calling_a_population_composes_with_the_callers_trace() -> None:
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        ordered_masses(UNIFORM)()

    assert {"source_frame_mass_1", "source_frame_mass_2", "mass_ratio"} <= set(trace)


def test_population_is_a_pytree_with_parameter_leaves() -> None:
    bound = ordered_masses(UNIFORM)
    leaves, _ = jax.tree.flatten(bound)
    assert len(leaves) == 2

    log_prob = jax.jit(lambda p, samples: p.log_prob(samples))
    samples = bound.sample(jax.random.key(0), 8)
    assert_close(log_prob(bound, samples), bound.log_prob(samples))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sampling", ["random", "sobol"])
def test_draws_are_ordered_and_replay_to_the_analytic_density(
    family: Literal["uniform", "gaussian"], sampling: Sampling
) -> None:
    bound = coba.bns(FAMILIES[family], mass_model=family)
    samples, log_q = bound.sample_and_log_prob(jax.random.key(3), 64, sampling=sampling)

    assert np.all(samples[MASSES[0]] >= samples[MASSES[1]])
    assert log_q.shape == (64,)
    assert_close(log_q, bound.log_prob(samples))
    pair = {name: samples[name] for name in MASSES}
    densities = [
        dist.Uniform(0.0, 2000.0).log_prob(samples[name])
        for name in ("lambda_1", "lambda_2")
    ]
    spins = [
        dist.Uniform(-0.05, 0.05).log_prob(samples[name])
        for name in ("spin_1z", "spin_2z")
    ]
    expected = ordered_pair_log_prob(family, pair) + sum(densities) + sum(spins)
    assert_close(log_q, expected)


def test_sobol_draws_are_a_balanced_net() -> None:
    samples = ordered_masses(UNIFORM).sample_qmc(jax.random.key(1), 32)
    primary = np.sort(np.asarray(samples[MASSES[0]]))
    cdf = ((primary - 1.0) / 1.5) ** 2  # ty: ignore[unsupported-operator]

    assert np.all(np.diff(np.floor(cdf * 32)) >= 0)
    assert set(np.floor(cdf * 32).astype(int)) == set(range(32))


def test_sobol_needs_a_power_of_two() -> None:
    with pytest.raises(ValueError, match="power of two"):
        ordered_masses(UNIFORM).sample_qmc(jax.random.key(0), 12)


def test_icdf_maps_unit_cube_points_to_columns() -> None:
    columns = ordered_masses(UNIFORM).icdf(jnp.full((1, 2), 0.5))

    mass_1 = 1.0 + 1.5 * np.sqrt(0.5)
    assert_close(columns["source_frame_mass_1"], [mass_1])
    assert_close(columns["source_frame_mass_2"], [1.0 + (mass_1 - 1.0) / 2.0])
    assert_close(columns["mass_ratio"], [(1.0 + (mass_1 - 1.0) / 2.0) / mass_1])


def test_scoring_requires_every_stochastic_column() -> None:
    samples = ordered_masses(UNIFORM).sample(jax.random.key(0), 4)
    partial = {MASSES[0]: samples[MASSES[0]]}

    with pytest.raises(KeyError, match="source_frame_mass_2"):
        ordered_masses(UNIFORM).log_prob(partial)
    with handlers.seed(rng_seed=0), pytest.raises(KeyError):
        ordered_masses(UNIFORM).log_prob(partial)


def test_deterministic_columns_are_recomputed_and_excluded_from_the_density() -> None:
    bound = ordered_masses(UNIFORM)
    samples = bound.sample(jax.random.key(0), 8)
    stale = {**samples, "mass_ratio": jnp.full(8, 123.0)}

    assert_close(bound.log_prob(stale), bound.log_prob(samples))
    assert_close(
        bound.log_prob(samples),
        jnp.full(8, jnp.log(2.0) - 2.0 * jnp.log(1.5)),
    )


@pytest.mark.parametrize(
    ("params", "m1", "m2"),
    [
        (UNIFORM, 1.3, 1.4),  # unordered
        ({**UNIFORM, "minimum_mass": 1.35}, 1.4, 1.3),  # below the lower edge
        (UNIFORM, 2.6, 1.2),  # above the upper edge
    ],
)
def test_density_is_zero_outside_the_support(
    params: dict[str, float], m1: float, m2: float
) -> None:
    samples = {MASSES[0]: jnp.array([m1]), MASSES[1]: jnp.array([m2])}

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = ordered_masses(params).log_prob(samples)
    assert np.isneginf(np.asarray(log_prob)).all()


def test_library_calls_are_isolated_inside_an_outer_model() -> None:
    def outer(observed: jax.Array) -> None:
        width = numpyro.sample("mass_width", dist.Uniform(1.0, 2.0))
        bound = ordered_masses({**UNIFORM, "mass_width": width})
        samples = bound.sample(jax.random.key(0), 4)
        total = jnp.sum(bound.log_prob(samples))
        numpyro.sample("obs", dist.Normal(total, 1.0), obs=observed)

    trace = handlers.trace(handlers.seed(outer, 0)).get_trace(jnp.asarray(0.0))

    assert set(trace) == {"mass_width", "obs"}


def test_a_model_without_icdf_still_draws_and_scores() -> None:
    bound = without_icdf({"rate": 2.0})
    samples, log_q = bound.sample_and_log_prob(jax.random.key(0), 16)

    assert_close(log_q, dist.Poisson(2.0).log_prob(samples["x"]))
    with pytest.raises(NotImplementedError):
        bound.sample_qmc(jax.random.key(0), 16)
