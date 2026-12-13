"""ReweightedCatalogBackground: per-point reweighting agrees with a fixed target."""

from __future__ import annotations

import functools
import time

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
)
from jax.typing import ArrayLike
from tolerances import assert_close

from astrogwb.background import BackgroundPrediction
from astrogwb.background.importance import (
    CatalogBackground,
    ReferenceCatalog,
    ReweightedCatalogBackground,
)
from astrogwb.populations import coba
from astrogwb.rates import GaussLegendre

Z_REF = 0.1
REDSHIFT = GaussLegendre(12, 0.1, 3.0)
PARAMS = {**POPULATION_PARAMS, "xi_0": 1.0, "xi_n": 1.91}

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


def _reweighted(catalog: ReferenceCatalog, population=coba.bns):
    return ReweightedCatalogBackground(
        catalog,
        rate=MOCK_EVENT_RATE,
        frequencies=np.asarray(catalog.frequencies)[1::2],
        redshift=REDSHIFT,
        population=population,
    )


def _fixed(catalog: ReferenceCatalog, params) -> CatalogBackground:
    return build_reference_spectrum(
        catalog,
        frequencies=np.asarray(catalog.frequencies)[1::2],
        target=coba.bns(params),
        num_redshift_nodes=12,
        minimum_redshift=0.1,
        maximum_redshift=3.0,
    )


def _moment(prediction: BackgroundPrediction) -> jax.Array:
    assert prediction.intensity_second_moment is not None
    return prediction.intensity_second_moment


@pytest.mark.parametrize("mass_width", [1.5, 1.2], ids=["proposal", "narrower"])
def test_it_agrees_with_a_fixed_target_at_the_same_parameters(
    catalog, mass_width
) -> None:
    params = {**PARAMS, "mass_width": mass_width}

    result = _reweighted(catalog)(params, second_moment=True)
    expected = _fixed(catalog, params)(params, second_moment=True)

    assert_close(result.spectral_density, expected.spectral_density)
    assert_close(_moment(result), _moment(expected))
    assert result.total_merger_rate is not None
    assert expected.total_merger_rate is not None
    assert_close(result.total_merger_rate, expected.total_merger_rate)
    assert_close(
        result.diagnostics["importance_relative_ess"],
        expected.diagnostics["importance_relative_ess"],
    )


def test_the_target_follows_the_parameters_at_every_call(catalog) -> None:
    background = _reweighted(catalog)
    predict = jax.jit(lambda b, p: b(p, second_moment=True))

    for mass_width in (1.5, 1.3, 1.1):
        params = {**PARAMS, "mass_width": mass_width}
        assert_close(
            predict(background, params).spectral_density,
            _fixed(catalog, params)(params).spectral_density,
        )


def test_the_mean_alone_skips_the_gram_matrix(catalog) -> None:
    prediction = _reweighted(catalog)(PARAMS)

    assert prediction.intensity_second_moment is None


def test_a_smooth_target_has_population_gradients(catalog) -> None:
    gaussian = functools.partial(coba.bns, mass_model="gaussian")
    background = _reweighted(catalog, gaussian)
    base = {**PARAMS, "mass_mean": 1.3, "mass_sigma": 0.3}

    def total(mass_mean: ArrayLike) -> jax.Array:
        prediction = background({**base, "mass_mean": mass_mean}, second_moment=True)
        return jnp.sum(prediction.spectral_density) + jnp.sum(_moment(prediction))

    value = 1.3
    step = 1e-5
    finite_difference = (total(value + step) - total(value - step)) / (2 * step)

    assert_close(jax.grad(total)(value), finite_difference, rtol=1e-5)


def test_the_catalog_needs_its_proposal_density(generator) -> None:
    samples = draw_bns_sources(POPULATION_PARAMS, jax.random.key(3), 8)
    catalog = ReferenceCatalog.from_samples(
        generator,
        samples,
        intrinsic_sites=[name for name in samples if name != "inclination"],
        proposal_log_prob=None,
        reference_redshift=Z_REF,
        parameters=POPULATION_PARAMS,
    )

    with pytest.raises(ValueError, match="proposal density"):
        _reweighted(catalog)


@pytest.mark.parametrize("second_moment", [False, True], ids=["diagonal", "dense"])
def test_repeated_call_cost_by_catalog_size(generator, second_moment) -> None:
    """Repeated-call benchmark; run with ``-s`` to print the per-call times."""
    for num_samples in (64, 256, 1024):
        background = _reweighted(_catalog(generator, num_samples))
        predict = jax.jit(lambda b, p: b(p, second_moment=second_moment))
        jax.block_until_ready(predict(background, PARAMS))
        start = time.perf_counter()
        for _ in range(5):
            prediction = jax.block_until_ready(predict(background, PARAMS))
        elapsed = (time.perf_counter() - start) / 5
        print(f"N={num_samples} second_moment={second_moment}: {elapsed * 1e3:.2f} ms")
        assert np.all(np.isfinite(prediction.spectral_density))
