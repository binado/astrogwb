r"""Component-mass distributions used by the BNS population models.

:class:`MaxOfTwoNormalsDistribution` is the primary-mass marginal of two
i.i.d. Gaussians after ordering. Paired with a ``TruncatedNormal(..., high=m1)``
secondary it gives the joint ``2\,\mathcal{N}(m_1)\,\mathcal{N}(m_2)`` on
``m_1 \ge m_2``. :class:`MaxOfTwoUniformsDistribution` is the same for two
i.i.d. uniforms, paired with a ``Uniform(low, m1)`` secondary.

Both have a closed-form inverse CDF, so a population built from them can be
drawn with :meth:`~astrogwb.populations.Population.sample_qmc` on quasi-random
points.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.scipy.special import ndtri
from jax.typing import ArrayLike
from numpyro.distributions.util import promote_shapes, validate_sample


class MaxOfTwoNormalsDistribution(dist.Distribution):
    r"""Larger of two i.i.d. normals.

    If :math:`X, Y \sim \mathcal{N}(\mu, \sigma^2)` independently, this is the
    law of :math:`\max(X, Y)`. The density is ``2 \phi(x) \Phi(x)`` in standard
    units; the CDF is :math:`[\Phi((x-\mu)/\sigma)]^2`; sampling draws two
    i.i.d. component normals and returns the larger. The inverse CDF is
    :math:`\mu + \sigma\,\Phi^{-1}(\sqrt{q})`.

    Parameters
    ----------
    loc
        Mean :math:`\mu` of each component.
    scale
        Standard deviation :math:`\sigma` of each component.
    validate_args
        Forwarded to :class:`~numpyro.distributions.Distribution`.
    """

    arg_constraints = {  # noqa: RUF012
        "loc": dist.constraints.real,
        "scale": dist.constraints.positive,
    }
    support = dist.constraints.real
    reparametrized_params = ["loc", "scale"]  # noqa: RUF012
    # `_normal` is listed because `tree_unflatten` does not re-run `__init__`.
    pytree_data_fields = ("_normal", "loc", "scale")

    def __init__(
        self,
        loc: ArrayLike = 0.0,
        scale: ArrayLike = 1.0,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.loc, self.scale = promote_shapes(loc, scale)
        self._normal = dist.Normal(self.loc, self.scale)
        batch_shape = jnp.broadcast_shapes(jnp.shape(loc), jnp.shape(scale))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(
        self, key: jax.Array | None, sample_shape: tuple[int, ...] = ()
    ) -> jax.Array:
        """Two i.i.d. component normals, then the larger of the pair.

        Parameters
        ----------
        key
            JAX random key.
        sample_shape
            Leading shape of the samples.
        """
        assert key is not None
        eps = jax.random.normal(key, shape=(2,) + sample_shape + self.batch_shape)
        return jnp.asarray(self.loc + self.scale * jnp.max(eps, axis=0))

    @validate_sample
    def log_prob(self, value: ArrayLike) -> jax.Array:
        """Evaluate the log probability density at ``value``.

        Parameters
        ----------
        value
            Value to evaluate.
        """
        return jnp.asarray(
            jnp.log(2.0) + self._normal.log_prob(value) + self._normal.log_cdf(value)
        )

    def cdf(self, value: ArrayLike) -> jax.Array:
        """Evaluate the cumulative distribution function at ``value``.

        Parameters
        ----------
        value
            Value to evaluate.
        """
        return jnp.asarray(self._normal.cdf(value) ** 2)

    def icdf(self, q: ArrayLike) -> jax.Array:
        """Evaluate the inverse cumulative distribution function at ``q``.

        Parameters
        ----------
        q
            Cumulative probability.
        """
        return jnp.asarray(self.loc + self.scale * ndtri(jnp.sqrt(q)))


class MaxOfTwoUniformsDistribution(dist.Distribution):
    r"""Larger of two i.i.d. uniforms on :math:`[a, a + w]`.

    The law of :math:`\max(X, Y)` for :math:`X, Y \sim \mathcal{U}(a, a + w)`
    independently: :math:`\mathrm{Beta}(2, 1)` scaled to the interval. The
    density is :math:`2 (x - a) / w^2`, the CDF :math:`((x - a)/w)^2`, and the
    inverse CDF :math:`a + w \sqrt{q}`, in closed form where NumPyro's
    ``Beta.icdf`` needs TensorFlow Probability. Sampling inverts a uniform draw.

    Parameters
    ----------
    low
        Lower edge :math:`a` of each component.
    width
        Width :math:`w` of each component's interval.
    validate_args
        Forwarded to :class:`~numpyro.distributions.Distribution`.
    """

    arg_constraints = {  # noqa: RUF012
        "low": dist.constraints.real,
        "width": dist.constraints.positive,
    }
    reparametrized_params = ["low", "width"]  # noqa: RUF012
    pytree_data_fields = ("low", "width")

    def __init__(
        self,
        low: ArrayLike = 0.0,
        width: ArrayLike = 1.0,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.low, self.width = promote_shapes(low, width)
        batch_shape = jnp.broadcast_shapes(jnp.shape(low), jnp.shape(width))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    @dist.constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> dist.constraints.Constraint:
        """Return the interval supported by the distribution."""
        return dist.constraints.interval(self.low, self.low + self.width)

    def sample(
        self, key: jax.Array | None, sample_shape: tuple[int, ...] = ()
    ) -> jax.Array:
        """Inverse-CDF draw from one uniform per element.

        Parameters
        ----------
        key
            JAX random key.
        sample_shape
            Leading shape of the samples.
        """
        assert key is not None
        return self.icdf(jax.random.uniform(key, shape=sample_shape + self.batch_shape))

    @validate_sample
    def log_prob(self, value: ArrayLike) -> jax.Array:
        """Evaluate the log probability density at ``value``.

        Parameters
        ----------
        value
            Value to evaluate.
        """
        return jnp.asarray(
            jnp.log(2.0) + jnp.log(value - self.low) - 2.0 * jnp.log(self.width)
        )

    def cdf(self, value: ArrayLike) -> jax.Array:
        """Evaluate the cumulative distribution function at ``value``.

        Parameters
        ----------
        value
            Value to evaluate.
        """
        return jnp.asarray(((jnp.asarray(value) - self.low) / self.width) ** 2)

    def icdf(self, q: ArrayLike) -> jax.Array:
        """Evaluate the inverse cumulative distribution function at ``q``.

        Parameters
        ----------
        q
            Cumulative probability.
        """
        return jnp.asarray(self.low + self.width * jnp.sqrt(q))
