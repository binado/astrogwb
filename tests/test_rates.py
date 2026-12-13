"""Event rate, flat LCDM binding and Gauss-Legendre quadrature."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from tolerances import assert_close

from astrogwb.cosmology import FlatLCDM, differential_comoving_volume
from astrogwb.rates import (
    EventRate,
    GaussLegendre,
    differential_merger_rate,
    madau_dickinson,
    madau_dickinson_rate,
)

PARAMS = {
    "H0": 67.66,
    "Omega_m": 0.3096,
    "gamma": 2.35,
    "kappa": 4.4,
    "z_peak": 2.14,
    "R0": 240.0,
}
RATE = EventRate(merger_rate=madau_dickinson, cosmology=FlatLCDM)
REDSHIFT = GaussLegendre(64, 0.01, 20.0)


def test_differential_rate_matches_the_kernels() -> None:
    z = jnp.linspace(0.1, 5.0, 7)
    expected = differential_merger_rate(
        z,
        madau_dickinson_rate(z, 2.35, 4.4, 2.14, 240.0),
        PARAMS["H0"],
        PARAMS["Omega_m"],
    )
    assert_close(RATE.differential_rate(z, PARAMS), expected)


def test_flat_lcdm_volume_is_the_kernel() -> None:
    z = jnp.array([0.5, 2.0])
    assert_close(
        FlatLCDM(PARAMS).differential_comoving_volume(z),
        differential_comoving_volume(z, PARAMS["H0"], PARAMS["Omega_m"]),
    )


def test_gauss_legendre_integrates_a_polynomial_in_the_scale_factor_exactly() -> None:
    nodes, weights = GaussLegendre(5, 1.0, 3.0).nodes_and_weights()
    # (1 + z)^-5 is a degree-3 polynomial in a = 1 / (1 + z) after dz = da / a^2.
    exact = (2.0**-4 - 4.0**-4) / 4.0
    assert_close(jnp.sum(weights * (1.0 + nodes) ** -5), exact)


def test_redshift_law_integrates_to_one_and_matches_the_total_rate() -> None:
    law = RATE.redshift_distribution(PARAMS, redshift=REDSHIFT, num_grid=4000)
    grid = jnp.linspace(0.01, 20.0, 20001)
    assert_close(jnp.trapezoid(jnp.exp(law.log_prob(grid)), grid), 1.0, rtol=1e-5)
    # The law is the differential rate over the same integral as total_rate.
    total = RATE.total_rate(PARAMS, redshift=REDSHIFT)
    assert_close(law.norm, total, rtol=1e-5)
    assert_close(
        law.log_prob(1.0),
        jnp.log(RATE.differential_rate(1.0, PARAMS) / total),
        rtol=1e-4,
    )


def test_interpolated_cdf_agrees_with_quadrature() -> None:
    law = RATE.redshift_distribution(PARAMS, redshift=REDSHIFT, num_grid=4000)
    z = jnp.asarray(2.0)
    partial = RATE.total_rate(PARAMS, redshift=GaussLegendre(64, 0.01, z))
    total = RATE.total_rate(PARAMS, redshift=REDSHIFT)
    assert_close(law.icdf(partial / total), z, rtol=1e-4)


def test_r0_scales_the_rate_and_leaves_the_draws_unchanged() -> None:
    scaled = {**PARAMS, "R0": 3.0 * PARAMS["R0"]}
    assert_close(
        RATE.total_rate(scaled, redshift=REDSHIFT),
        3.0 * RATE.total_rate(PARAMS, redshift=REDSHIFT),
    )
    u = jnp.linspace(0.05, 0.95, 9)
    assert_close(
        RATE.redshift_distribution(scaled, redshift=REDSHIFT).icdf(u),
        RATE.redshift_distribution(PARAMS, redshift=REDSHIFT).icdf(u),
    )


def test_modified_propagation_leaves_counts_and_law_unchanged() -> None:
    modified = {**PARAMS, "xi_0": 0.8, "xi_n": 1.5}
    assert_close(
        RATE.total_rate(modified, redshift=REDSHIFT),
        RATE.total_rate(PARAMS, redshift=REDSHIFT),
    )
    u = jnp.linspace(0.05, 0.95, 9)
    assert_close(
        RATE.redshift_distribution(modified, redshift=REDSHIFT).icdf(u),
        RATE.redshift_distribution(PARAMS, redshift=REDSHIFT).icdf(u),
    )


def test_total_rate_is_jittable_without_recompiling_per_value() -> None:
    traces = []

    @jax.jit
    def total(h0, redshift):
        traces.append(None)
        return RATE.total_rate({**PARAMS, "H0": h0}, redshift=redshift)

    total(60.0, REDSHIFT)
    total(70.0, GaussLegendre(64, 0.02, 10.0))
    assert len(traces) == 1
