r"""The background spectrum as a redshift quadrature over an intrinsic sample.

The spectrum is an expectation over sources. Only the intrinsic parameters
are left to Monte Carlo here: redshift is integrated on the fixed nodes of a
:class:`~astrogwb.rates.GaussLegendre` rule, and inclination is averaged
exactly. Every one of :math:`N` intrinsic draws is placed at each of :math:`Z`
nodes, so

.. math::

    S(f) = \sum_j w_j\, \frac{\mathrm{d}\mathcal R}{\mathrm{d}z}(z_j)
        \left[\frac{d^{\mathrm{ref}}}{d_{GW}(z_j)}\right]^2
        \frac{1}{N} \sum_k \omega_k\, (2/5) P(f; \theta_k, z_j),

with :math:`P` the intensity at reference distance :math:`d^{\mathrm{ref}}`,
:math:`\omega_k` the fixed ratio of the target to the drawn intrinsic density
(one when they coincide), and :math:`\mathrm{d}\mathcal R/\mathrm{d}z` the
observer-frame event rate of :class:`~astrogwb.rates.EventRate`. Inclination is
fixed at zero (face-on), and the stored intensity is literal
:math:`|h_+|^2 + |h_\times|^2`. The mean receives the explicit factor
:data:`INCLINATION_MEAN`; this is exact only for the :math:`(2, 2)` mode alone.

The intensity is not generated at every node. For a :math:`(2, 2)`-mode,
aligned-spin, quasi-circular waveform the strain depends on mass only through
:math:`M_d f` and an overall :math:`M_d^2`, with :math:`M_d = M (1 + z)`, so the
intensity of a draw generated at the reference redshift :math:`z_{\mathrm{ref}}`
(chosen by the caller, at or below the interval's lower edge) is, at any redshift,

.. math::

    P(f; \theta, z) = s^4 \left[\frac{d^{\mathrm{ref}}}{d_{GW}(z)}\right]^2
        P_{\mathrm{ref}}(f s; \theta), \qquad s = \frac{1 + z}{1 + z_{\mathrm{ref}}},

with :math:`d^{\mathrm{ref}} = d_{GW}(z_{\mathrm{ref}})` at the reference
parameters. One catalog serves every interval whose lower edge is at or above
:math:`z_{\mathrm{ref}}`.

A catalog realization over an observation time :math:`T` is a Poisson sum
:math:`\sum_i P_i / T` over the real mergers, so it scatters about the spectrum
above. By Campbell's theorem its variance in each bin is the rate times the
second moment of the intensity, over :math:`T`. Waveform-intensity rescalings enter
squared; quadrature and importance weights each enter once:

.. math::

    \mathrm{Var}\, S(f) = \frac{c_\iota}{T} \sum_j w_j\,
        \frac{\mathrm{d}\mathcal R}{\mathrm{d}z}(z_j)
        \left[\frac{d^{\mathrm{ref}}}{d_{GW}(z_j)}\right]^4 s_j^8\,
        \frac{1}{N} \sum_k \omega_k\, P_{\mathrm{ref}}^2(f s_j; \theta_k),

with :math:`c_\iota` = :data:`INCLINATION_RAW_SECOND_MOMENT` restoring the
inclination scatter the pinned catalog lacks. Its redshift integrand is steeper
than the mean's near the lower edge, so its node count needs its own
convergence check.

Unchecked contracts:

- The population's source model is independent of inclination, which is
  isotropic.
- The waveform is :math:`(2, 2)`-mode, aligned-spin and quasi-circular: its
  intensity is a function of :math:`M_d f` times :math:`M_d^2`.
- The target and proposal log densities cover the same intrinsic variables and
  measure, and the proposal covers the target wherever it contributes.
  Redshift is integrated independently.
- The catalog's reference redshift is at or below the interval's lower edge.
- The reference catalog's frequency grid starts at or below the observed
  grid's and extends past the highest detector-frame merger frequency at the
  lower edge: intensity above it is zero.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from astrogwb.rates import GaussLegendre

__all__ = ["INCLINATION_MEAN", "INCLINATION_RAW_SECOND_MOMENT"]

#: Isotropic mean relative to face-on intensity, for the (2, 2) mode alone.
INCLINATION_MEAN = 2.0 / 5.0

#: Isotropic raw intensity product relative to the face-on product.
INCLINATION_RAW_SECOND_MOMENT = 71.0 / 315.0


def _node_intensity(
    mean_intensity: jax.Array,
    log_reference_frequencies: jax.Array,
    query_log_frequencies: jax.Array,
    amplitude: jax.Array,
) -> jax.Array:
    r"""The mean intensity ``(F_ref,)`` placed at every node: ``(F, Z)``.

    Interpolated in :math:`\ln f` at every ``f s_j`` and scaled by
    ``amplitude``, ``(Z,)``.
    """
    return amplitude * jnp.interp(
        query_log_frequencies, log_reference_frequencies, mean_intensity, right=0.0
    )


def _redshift_nodes(
    redshift: GaussLegendre, reference_redshift: float
) -> tuple[np.ndarray, np.ndarray]:
    """Validated quadrature nodes and weights, on the host.

    Raises
    ------
    ValueError
        If the bounds are not ``0 <= minimum < maximum``, or the lower edge is
        below ``reference_redshift``.
    """
    minimum, maximum = (
        float(jnp.asarray(redshift.minimum_redshift)),
        float(jnp.asarray(redshift.maximum_redshift)),
    )
    if not 0.0 <= minimum < maximum:
        raise ValueError("redshift bounds must satisfy 0 <= minimum < maximum")
    if minimum < reference_redshift:
        raise ValueError(
            f"the interval's lower edge, {minimum}, is below the reference "
            f"redshift {reference_redshift} the catalog was generated at"
        )
    nodes, weights = redshift.nodes_and_weights()
    return np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def _query_log_frequencies(
    frequencies: ArrayLike, nodes: np.ndarray, reference_redshift: float
) -> np.ndarray:
    r""":math:`\ln (f s_j)` for the observed grid and every node, ``(F, Z)``."""
    scale = (1.0 + nodes) / (1.0 + reference_redshift)
    return np.log(np.asarray(frequencies, dtype=np.float64))[:, None] + np.log(scale)
