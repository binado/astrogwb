"""Bound source populations and the ``@population`` decorator.

A population is an ordinary NumPyro generative function of one parameter
mapping. :func:`population` turns it into a factory: calling the factory binds
parameters without drawing anything, and calling the resulting
:class:`Population` executes the model in the active NumPyro context.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any

import jax
from jax.typing import ArrayLike

from astrogwb.populations._handlers import (
    Sampling,
    icdf_columns,
    sample_and_logprob,
    sample_sources_qmc,
)
from astrogwb.populations._types import Parameters

__all__ = ["Population", "population"]

type PopulationFunction = Callable[[Parameters], Any]


@jax.tree_util.register_pytree_node_class
class Population:
    r"""A NumPyro generative model bound to parameter values.

    The population is a pytree: the model is static and the parameters are the
    leaves, so it can cross ``jit``, ``vmap`` and ``grad`` boundaries.

    The model must declare scalar sample sites and be normalized. Library
    sampling and scoring run in an isolated trace under a batch plate, so an
    enclosing handler never sees their sites. Calling the population directly
    does compose with the caller's handlers.

    Unchecked contracts:

    - Scoring needs every stochastic site as a column in ``samples``; deterministic
      columns are recomputed and excluded from the density.
    - :meth:`sample_qmc` and :meth:`icdf` need an ``icdf`` on every free site.
    - Distributions should be built with ``validate_args=True`` so that values
      outside the support score :math:`-\infty`.

    Parameters
    ----------
    model
        Function of one parameter mapping that declares NumPyro sites.
    params
        Numeric parameter values, by name.
    """

    def __init__(self, model: PopulationFunction, params: Parameters) -> None:
        self.model = model
        self.params = dict(params)

    def tree_flatten(self) -> tuple[tuple[dict[str, ArrayLike]], PopulationFunction]:
        """Split into the parameter leaves and the static model."""
        return (self.params,), self.model

    @classmethod
    def tree_unflatten(
        cls, model: PopulationFunction, children: tuple[Parameters]
    ) -> Population:
        """Rebuild from :meth:`tree_flatten` output."""
        return cls(model, children[0])

    def __call__(self) -> Any:
        """Execute the model in the active NumPyro context."""
        return self.model(self.params)

    def sample(self, key: jax.Array, num_samples: int) -> dict[str, jax.Array]:
        """Draw independent sources.

        Parameters
        ----------
        key
            JAX random key.
        num_samples
            Number of sources.

        Returns
        -------
        dict
            One ``(num_samples,)`` column per sample and deterministic site.
        """
        columns, _ = sample_and_logprob(
            self, key, num_samples=num_samples, density_sites=()
        )
        return columns

    def sample_qmc(self, key: jax.Array, num_samples: int) -> dict[str, jax.Array]:
        """Draw sources on a scrambled Sobol net.

        The net is generated on the host, so this cannot run under ``jit``.
        Free sample sites consume Sobol coordinates in execution order, and
        the leading coordinates are the most uniform.

        Parameters
        ----------
        key
            JAX random key.
        num_samples
            Number of sources, a power of two.

        Raises
        ------
        ValueError
            If ``num_samples`` is not a power of two.
        """
        return sample_sources_qmc(self, key, num_samples=num_samples)

    def icdf(self, points: ArrayLike) -> dict[str, jax.Array]:
        """Map unit-cube points to source columns by inverse CDFs.

        Parameters
        ----------
        points
            Shape ``(N, D)``, with one coordinate in ``(0, 1)`` per free
            sample site in execution order.

        Returns
        -------
        dict
            One ``(N,)`` column per sample and deterministic site.
        """
        return icdf_columns(self, points)

    def log_prob(self, samples: Mapping[str, ArrayLike]) -> jax.Array:
        """Joint log density of each source.

        Parameters
        ----------
        samples
            One ``(N,)`` column per sample site.

        Returns
        -------
        jax.Array
            Shape ``(N,)``.

        Raises
        ------
        KeyError
            If a sample site has no column.
        """
        _, log_prob = sample_and_logprob(self, values=samples)
        return log_prob

    def sample_and_log_prob(
        self, key: jax.Array, num_samples: int, *, sampling: Sampling = "random"
    ) -> tuple[dict[str, jax.Array], jax.Array]:
        """Draw sources and score them.

        Parameters
        ----------
        key
            JAX random key.
        num_samples
            Number of sources; a power of two for ``"sobol"``.
        sampling
            ``"random"`` or ``"sobol"``.

        Returns
        -------
        tuple
            The columns and their ``(num_samples,)`` log density.
        """
        if sampling == "sobol":
            samples = self.sample_qmc(key, num_samples)
            return samples, self.log_prob(samples)
        return sample_and_logprob(self, key, num_samples=num_samples)


def population(model: PopulationFunction) -> Callable[[Parameters], Population]:
    """Turn a NumPyro generative function into a population factory.

    The undecorated function stays available as ``__wrapped__``.

    Parameters
    ----------
    model
        Function of one parameter mapping that declares NumPyro sites.

    Returns
    -------
    Callable
        A function binding parameters to a :class:`Population`.
    """

    @functools.wraps(model)
    def bind(params: Parameters) -> Population:
        return Population(model, params)

    return bind
