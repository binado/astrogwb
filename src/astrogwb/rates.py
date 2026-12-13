r"""Merger-rate densities, observer-frame event rates and redshift quadrature.

Kept free of NumPyro, so analytic callers of :math:`\psi(z)` do not import it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from astrogwb.constants import SECONDS_PER_YEAR
from astrogwb.cosmology import FlatLCDM, differential_comoving_volume
from astrogwb.distributions.interpolated import InterpolatedDistribution
from astrogwb.utils import gauss_legendre_nodes_weights

#: A source-frame merger-rate shape :math:`\psi(z)`, called as
#: ``fn(redshift, params)`` and returning an array shaped like ``redshift``.
type SourceFrameDistributionFn = Callable[
    [ArrayLike, Mapping[str, ArrayLike]], jax.Array
]


def madau_dickinson_rate(
    redshift: ArrayLike,
    gamma: ArrayLike,
    kappa: ArrayLike,
    z_peak: ArrayLike,
    R0: ArrayLike = 1.0,
) -> jax.Array:
    r"""Madau-like source-frame rate density in ``Gpc^-3 yr^-1``.

    The ``R0`` argument sets the value at zero redshift. With
    the default ``R0=1.0``, this returns the dimensionless shape
    :math:`\psi(z)` with :math:`\psi(0) = 1`.

    .. math::

        \psi(z) = \mathcal{R}_0 \mathcal{C}\,
            \frac{(1+z)^{\gamma}}{1 + \left(\frac{1+z}{1+z_p}\right)^{\gamma+\kappa}},
        \qquad
        \mathcal{C} = 1 + (1+z_p)^{-(\gamma+\kappa)}.

    Same parametrization as ``gwmock_pop.distributions.madau_dickinson``
    (Leuven Gravity Institute, BSD-3-Clause).

    Parameters
    ----------
    redshift
        Redshift.
    gamma
        Low-redshift rate exponent.
    kappa
        High-redshift rate exponent.
    z_peak
        Redshift of the rate turnover.
    R0
        Local merger rate density.
    """
    one_plus_z = 1.0 + jnp.asarray(redshift)
    # Promoted so the unary minus below type-checks (`numpy.bool_` has no `__neg__`).
    exponent = jnp.asarray(gamma) + jnp.asarray(kappa)
    normalization = 1.0 + (1.0 + z_peak) ** (-exponent)
    return jnp.asarray(R0) * (
        normalization
        * one_plus_z**gamma
        / (1.0 + (one_plus_z / (1.0 + z_peak)) ** exponent)
    )


def differential_merger_rate(
    redshift: ArrayLike,
    merger_rate: ArrayLike,
    hubble_constant: ArrayLike,
    omega_m: ArrayLike,
) -> jax.Array:
    """Observer-frame merger rate in mergers per second per unit redshift.

    Parameters
    ----------
    redshift
        Redshift at which to evaluate the integrand.
    merger_rate
        Source-frame merger-rate density at ``redshift``, in Gpc^-3 yr^-1.
    hubble_constant, omega_m
        Flat LambdaCDM cosmology, as in :mod:`astrogwb.cosmology`.
    """
    redshift = jnp.asarray(redshift)
    volume = differential_comoving_volume(redshift, hubble_constant, omega_m)
    rate = jnp.asarray(merger_rate) * volume / (1.0 + redshift)
    return 1e-9 * rate / SECONDS_PER_YEAR


def madau_dickinson(redshift: ArrayLike, params: Mapping[str, ArrayLike]) -> jax.Array:
    """Madau-Dickinson rate density reading ``R0``, ``gamma``, ``kappa``, ``z_peak``.

    Adapts :func:`madau_dickinson_rate` to the flat parameter mapping, so it
    can be used as the ``merger_rate`` of :class:`EventRate`.

    Parameters
    ----------
    redshift
        Redshift.
    params
        Hyperparameter values.
    """
    return madau_dickinson_rate(
        redshift, params["gamma"], params["kappa"], params["z_peak"], params["R0"]
    )


@dataclass(frozen=True)
class GaussLegendre:
    r"""Gauss-Legendre quadrature over a redshift interval, in the scale factor.

    The rule is Gauss-Legendre in :math:`a = 1/(1+z)`, so that
    :math:`\int f(z)\,dz = \int f(z(a))\,a^{-2}\,da`. Nodes thus crowd toward
    low redshift, where a window starting near zero has most of its structure.

    Parameters
    ----------
    num_nodes
        Number of nodes. Static under JIT.
    minimum_redshift, maximum_redshift
        Interval bounds.
    """

    num_nodes: int
    minimum_redshift: ArrayLike
    maximum_redshift: ArrayLike

    def nodes_and_weights(self) -> tuple[jax.Array, jax.Array]:
        """Nodes and weights of the rule, both of shape ``(num_nodes,)``."""
        scale, weights = gauss_legendre_nodes_weights(
            1.0 / (1.0 + jnp.asarray(self.maximum_redshift)),
            1.0 / (1.0 + jnp.asarray(self.minimum_redshift)),
            self.num_nodes,
        )
        return 1.0 / scale - 1.0, weights / scale**2


jax.tree_util.register_dataclass(
    GaussLegendre,
    data_fields=["minimum_redshift", "maximum_redshift"],
    meta_fields=["num_nodes"],
)


@dataclass(frozen=True)
class EventRate:
    r"""Observer-frame event rate of a merger-rate density in a cosmology.

    .. math::

        \frac{\mathrm{d}\mathcal{R}}{\mathrm{d}z}
        = \frac{R(z)}{1 + z}\frac{\mathrm{d}V_c}{\mathrm{d}z}

    with the unit conversion from Gpc^-3 yr^-1 and the time dilation
    :math:`1/(1+z)` applied once, here. Modified GW propagation
    (``xi_0``, ``xi_n``) changes distances only, so it leaves the rate unchanged.

    Parameters
    ----------
    merger_rate
        Callable ``merger_rate(z, params)`` returning the source-frame rate
        density in Gpc^-3 yr^-1.
    cosmology
        Factory ``cosmology(params)``, such as :class:`~astrogwb.cosmology.FlatLCDM`,
        returning an object with a ``differential_comoving_volume(z)`` method.
    """

    merger_rate: SourceFrameDistributionFn
    cosmology: Callable[[Mapping[str, ArrayLike]], FlatLCDM]

    def differential_rate(
        self, redshift: ArrayLike, params: Mapping[str, ArrayLike]
    ) -> jax.Array:
        """Mergers per second per unit redshift, all sky.

        Parameters
        ----------
        redshift
            Redshift.
        params
            Hyperparameter values.
        """
        redshift = jnp.asarray(redshift)
        volume = self.cosmology(params).differential_comoving_volume(redshift)
        rate = self.merger_rate(redshift, params) * volume / (1.0 + redshift)
        return 1e-9 * rate / SECONDS_PER_YEAR

    def total_rate(
        self, params: Mapping[str, ArrayLike], *, redshift: GaussLegendre
    ) -> jax.Array:
        """Mergers per second over the redshift interval.

        Parameters
        ----------
        params
            Hyperparameter values.
        redshift
            Quadrature rule and interval.
        """
        nodes, weights = redshift.nodes_and_weights()
        return jnp.sum(weights * self.differential_rate(nodes, params))

    def redshift_distribution(
        self,
        params: Mapping[str, ArrayLike],
        *,
        redshift: GaussLegendre,
        num_grid: int = 1000,
    ) -> InterpolatedDistribution:
        """Normalized redshift law proportional to :meth:`differential_rate`.

        The density is interpolated on a uniform grid of ``num_grid`` points
        over the interval, so its CDF agrees with :meth:`total_rate` to the
        trapezoid error of that grid.

        Parameters
        ----------
        params
            Hyperparameter values.
        redshift
            Interval of the law. Its quadrature nodes are not used.
        num_grid
            Number of grid points of the interpolated density.
        """
        grid = jnp.linspace(
            redshift.minimum_redshift, redshift.maximum_redshift, num_grid
        )
        return InterpolatedDistribution(grid, self.differential_rate(grid, params))
