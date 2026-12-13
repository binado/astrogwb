r"""BNS intrinsic source model of the COBA population.

:func:`bns` covers only the source-frame intrinsic parameters: masses, aligned
spins and tidal deformabilities. The caller supplies redshift, distance,
orientation and the merger rate. For the rate, use
:func:`astrogwb.rates.madau_dickinson_rate` directly.

Unchecked contracts:

- ``params`` carries ``minimum_mass`` and ``mass_width`` for
  ``mass_model="uniform"``, or ``mass_mean`` and ``mass_sigma`` for
  ``mass_model="gaussian"``. The optional ``maximum_aligned_spin_component``
  (default 0.05) and ``maximum_tidal_deformability`` (default 2000) bound the
  uniform spin and tidal priors.
- Component masses are an ordered pair: the first is the larger one. The
  uniform law has compact support, so a hyperparameter step that moves its
  edges can send catalog samples outside it; the Gaussian law has none.
- The intrinsic sites are independent of inclination, which is drawn
  separately; independence of redshift is structural, since the model never
  sees it. :mod:`astrogwb.background.importance.spectrum` relies on both.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from astrogwb.populations._types import Parameters
from astrogwb.populations.mass.gaussian_mass_pair import gaussian_mass_pair_model
from astrogwb.populations.mass.uniform_mass_pair import uniform_mass_pair_model
from astrogwb.populations.model import Population, population

__all__ = ["bns"]


def _intrinsic_sites(
    params: Parameters,
    draw_masses: Callable[[Parameters], tuple[jax.Array, jax.Array]],
) -> None:
    draw_masses(params)
    maximum_spin = jnp.asarray(params.get("maximum_aligned_spin_component", 0.05))
    spin_dist = dist.Uniform(-maximum_spin, maximum_spin, validate_args=True)
    numpyro.sample("spin_1z", spin_dist)
    numpyro.sample("spin_2z", spin_dist)
    maximum_lambda = params.get("maximum_tidal_deformability", 2000.0)
    lambda_dist = dist.Uniform(0.0, maximum_lambda, validate_args=True)
    numpyro.sample("lambda_1", lambda_dist)
    numpyro.sample("lambda_2", lambda_dist)


@population
def _uniform_bns(params: Parameters) -> None:
    _intrinsic_sites(params, uniform_mass_pair_model)


@population
def _gaussian_bns(params: Parameters) -> None:
    _intrinsic_sites(params, gaussian_mass_pair_model)


def bns(
    params: Parameters, *, mass_model: Literal["uniform", "gaussian"] = "uniform"
) -> Population:
    """Component masses, aligned spins and tidal deformabilities.

    Parameters
    ----------
    params
        Hyperparameter values; see the module docstring.
    mass_model
        ``"uniform"`` or ``"gaussian"`` ordered component masses. A static
        choice: each family is a distinct model.

    Returns
    -------
    Population
        The bound intrinsic BNS population.
    """
    factory = {"uniform": _uniform_bns, "gaussian": _gaussian_bns}[mass_model]
    return factory(params)
