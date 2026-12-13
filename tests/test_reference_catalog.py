"""ReferenceCatalog construction from a Population."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from astrogwb_mock_population import POPULATION_PARAMS, analytic_generator
from pydantic import BaseModel

from astrogwb.background.importance import CatalogModel, ReferenceCatalog
from astrogwb.populations import coba, population

Z_REF = 0.3
KEY = jax.random.PRNGKey(7)
N = 16


class Record(BaseModel):
    """A stand-in metadata record."""

    name: str


@pytest.fixture(scope="module")
def generator():
    return analytic_generator(10.0, 200.0, 10.0)


@pytest.fixture(scope="module")
def proposal():
    return coba.bns(POPULATION_PARAMS)


def _build(proposal, generator, **kwargs) -> ReferenceCatalog:
    return ReferenceCatalog.from_population(
        proposal,
        generator,
        key=KEY,
        num_samples=N,
        reference_redshift=Z_REF,
        parameters=POPULATION_PARAMS,
        **kwargs,
    )


@pytest.mark.parametrize("sampling", ["random", "sobol"])
def test_stored_density_matches_replay_on_the_saved_columns(
    proposal, generator, sampling
) -> None:
    catalog = _build(proposal, generator, sampling=sampling)

    replay = proposal.log_prob(catalog.intrinsic)

    assert catalog.num_samples == N
    assert set(catalog.intrinsic) == set(proposal.sample(KEY, 2))
    np.testing.assert_allclose(np.asarray(catalog.proposal_log_prob), replay)


def test_matches_from_samples_on_identical_columns(proposal, generator) -> None:
    catalog = _build(proposal, generator)
    samples = {k: jnp.asarray(v) for k, v in catalog.intrinsic.items()}

    other = ReferenceCatalog.from_samples(
        generator,
        samples,
        intrinsic_sites=list(samples),
        proposal_log_prob=catalog.proposal_log_prob,
        reference_redshift=Z_REF,
        parameters=POPULATION_PARAMS,
    )

    np.testing.assert_array_equal(catalog.intensity, other.intensity)
    assert catalog.reference_distance == other.reference_distance


def test_store_log_prob_false_skips_scoring(proposal, generator, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("scored")

    monkeypatch.setattr(type(proposal), "log_prob", fail)
    monkeypatch.setattr(type(proposal), "sample_and_log_prob", fail)

    catalog = _build(proposal, generator, store_log_prob=False)

    assert catalog.proposal_log_prob is None
    assert catalog.take(4).proposal_log_prob is None


def test_reweighting_a_catalog_without_density_fails(proposal, generator) -> None:
    catalog = _build(proposal, generator, store_log_prob=False)

    def build(**kwargs):
        return CatalogModel.from_catalog(
            catalog,
            merger_rate=lambda z, params: jnp.ones_like(z),
            frequencies=jnp.asarray([20.0, 40.0]),
            minimum_redshift=Z_REF,
            maximum_redshift=1.0,
            num_redshift_nodes=4,
            **kwargs,
        )

    build(target_matches_proposal=True)
    with pytest.raises(ValueError, match="store_log_prob"):
        build(log_prob=lambda intrinsic, params: jnp.zeros(N))


@pytest.mark.parametrize("store", [True, False])
def test_round_trip(proposal, generator, tmp_path: Path, store: bool) -> None:
    catalog = _build(proposal, generator, store_log_prob=store)

    reopened, _ = ReferenceCatalog.read(
        catalog.write(tmp_path / "c.h5", Record(name="x")), Record
    )

    np.testing.assert_array_equal(reopened.intensity, catalog.intensity)
    if store:
        np.testing.assert_array_equal(
            np.asarray(reopened.proposal_log_prob),
            np.asarray(catalog.proposal_log_prob),
        )
    else:
        assert reopened.proposal_log_prob is None


def test_old_format_must_be_regenerated(proposal, generator, tmp_path: Path) -> None:
    import h5py

    path = _build(proposal, generator).write(tmp_path / "c.h5", Record(name="x"))
    with h5py.File(path, "r+") as file:
        del file["format_version"]

    with pytest.raises(ValueError, match="regenerate"):
        ReferenceCatalog.read(path, Record)


@pytest.mark.parametrize("name", ["redshift", "luminosity_distance", "inclination"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_reserved_columns_are_rejected(generator, name, deterministic) -> None:
    @population
    def model(params):
        mass = numpyro.sample("mass_1", dist.Uniform(1.0, 2.0))
        if deterministic:
            numpyro.deterministic(name, mass)
        else:
            numpyro.sample(name, dist.Uniform(0.0, 1.0))

    with pytest.raises(ValueError, match="exclude"):
        ReferenceCatalog.from_population(
            model({}),
            generator,
            key=KEY,
            num_samples=N,
            reference_redshift=Z_REF,
            parameters=POPULATION_PARAMS,
        )
