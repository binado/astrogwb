r"""The spectral density and intensity second moment of a reference catalog.

A :class:`CatalogBackground` binds a
:class:`~astrogwb.background.importance.catalog.ReferenceCatalog` to an
:class:`~astrogwb.rates.EventRate` on the observed grid. It implements
:class:`~astrogwb.background.BackgroundModel`: at every parameter
point it predicts the spectral density :math:`S_h(f_k) = 2\mathcal R\langle
I(f_k)\rangle` of :mod:`astrogwb.background.importance.spectrum`, and the raw intensity
second moment of the connected covariance,

.. math::

    4\mathcal R\langle I(f_k)\, I(f_l)\rangle = c_\iota \sum_z \kappa_z\, s_z^8
        \left[W_z G W_z^T\right]_{kl}, \qquad
    G = \frac{1}{N} \sum_i w_i\, \mathbf P_i \mathbf P_i^T,

with :math:`\kappa_z` the quadrature weight times the event rate at node
:math:`z` times :math:`(d^{\mathrm{ref}}/d_{GW})^4`, :math:`s_z^4` the
node's intensity rescaling, :math:`W_z` its linear interpolation in
:math:`\ln f` from the reference grid, and :math:`G` the importance-weighted
Gram matrix of the face-on catalog intensity. The factor :math:`c_\iota`
(:data:`~astrogwb.background.importance.spectrum.INCLINATION_RAW_SECOND_MOMENT`) is the
isotropic inclination average of the face-on intensity product; the sky and
polarization scatter is the network's connected overlap
(the quadrupole's combination of
:func:`~astrogwb.detector.generalized_overlap_reduction_function`).

The target is fixed at construction. The importance weights
:math:`w_i = p(\theta_i) / q(\theta_i)` are ordinary, not self-normalized, and
computed once, so the weighted mean intensity and relative effective sample
size are cached as well. Without a target the weights are one: no density is
evaluated and no weight array is built. The proposal must cover the target
wherever it contributes.
:class:`ReweightedCatalogBackground` instead scores the catalog at every
parameter point with the same moment kernels.

The redshift nodes and the reference redshift are fixed, so the query
frequencies, and with them :math:`W_z`, do not depend on the parameters. Each
row of :math:`W_z` has at most two nonzero weights, held as indices and
weights, ``(Z, F)`` and ``(Z, F, 2)``. The node moments :math:`s_z^8 W_z G
W_z^T`, ``(Z, F, F)``, cost :math:`O(F_{\rm ref}^2 N)` and are formed only by
:meth:`CatalogBackground.prepare` with ``second_moment=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from astrogwb.background.model import BackgroundPrediction
from astrogwb.cosmology import gw_distance_ratio
from astrogwb.populations import Population
from astrogwb.rates import EventRate, GaussLegendre
from astrogwb.utils import years_to_seconds

from .catalog import ReferenceCatalog
from .diagnostics import relative_ess
from .spectrum import (
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
    _node_intensity,
    _query_log_frequencies,
    _redshift_nodes,
)

__all__ = ["CatalogBackground", "ReweightedCatalogBackground"]


def _interpolation_weights(
    query: ArrayLike, reference: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    r"""Linear interpolation from ``reference`` to ``query`` as two weights per row.

    Returns the lower reference index :math:`i_k`, ``(F,)``, and the weights
    :math:`(1 - t_k, t_k)` of entries :math:`i_k` and :math:`i_k + 1`,
    ``(F, 2)``, such that :math:`\sum_a w_{k,a} v_{i_k + a}` equals
    ``jnp.interp(query, reference, v, right=0.0)`` for any ``v``: queries
    below ``reference`` take its first value, queries above it zero.

    Parameters
    ----------
    query
        Points to interpolate at, ``(F,)``.
    reference
        Increasing reference points, ``(F_ref,)``, at least two.
    """
    query = jnp.asarray(query)
    reference = jnp.asarray(reference)
    index = jnp.clip(
        jnp.searchsorted(reference, query, side="right") - 1,
        0,
        reference.shape[0] - 2,
    )
    lower, upper = reference[index], reference[index + 1]
    fraction = jnp.clip((query - lower) / (upper - lower), 0.0, 1.0)
    weights = jnp.stack([1.0 - fraction, fraction], axis=-1)
    return index, jnp.where((query > reference[-1])[:, None], 0.0, weights)


def _node_moment(index: jax.Array, weights: jax.Array, gram: jax.Array) -> jax.Array:
    """:math:`W G W^T` for one node's interpolation, from four gathered slices, ``(F, F)``."""
    rows = jnp.stack([index, index + 1], axis=1)
    block = gram[rows[:, :, None, None], rows[None, None, :, :]]
    return jnp.einsum("ka,kalb,lb->kl", weights, block, weights)


def _node_moments(
    index: jax.Array, weights: jax.Array, gram: jax.Array, amplitude: jax.Array
) -> jax.Array:
    r""":math:`s_z^8 W_z G W_z^T` at every node, ``(Z, F, F)``."""
    moments = jax.lax.map(
        lambda inputs: _node_moment(inputs[0], inputs[1], gram), (index, weights)
    )
    return amplitude[:, None, None] ** 2 * moments


@dataclass(frozen=True)
class _CatalogMoments:
    r"""A catalog background reduced to its moments.

    Carries the cached moments, the interpolation data and the rate and
    geometry inputs, and no per-source array. A
    :class:`~astrogwb.background.BackgroundModel`. ``node_moments`` is ``None``
    until a second moment is prepared, and a request for one then fails rather
    than building it inside a transformation.
    """

    mean_intensity: jax.Array
    node_moments: jax.Array | None
    relative_ess: jax.Array
    interpolation_index: jax.Array
    interpolation_weight: jax.Array
    log_reference_frequencies: jax.Array
    query_log_frequencies: jax.Array
    frequencies: jax.Array
    amplitude: jax.Array
    redshift: jax.Array
    redshift_weights: jax.Array
    reference_distance: jax.Array
    rate: EventRate

    def _terms(self, params: Mapping[str, ArrayLike]) -> tuple[jax.Array, jax.Array]:
        r"""Quadrature-weighted event rate and :math:`(d^{\mathrm{ref}}/d_{GW})^2`, ``(Z,)``."""
        event_rate = self.redshift_weights * self.rate.differential_rate(
            self.redshift, params
        )
        gw_distance = gw_distance_ratio(self.redshift, params) * self.rate.cosmology(
            params
        ).luminosity_distance(self.redshift)
        return event_rate, (self.reference_distance / gw_distance) ** 2

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        r"""The spectral density :math:`S_h` at ``params``, ``(F,)``.

        Parameters
        ----------
        params
            Model parameter values.
        """
        return self._spectral_density(*self._terms(params))

    def _spectral_density(self, event_rate: jax.Array, ratio: jax.Array) -> jax.Array:
        node_intensity = _node_intensity(
            self.mean_intensity,
            self.log_reference_frequencies,
            self.query_log_frequencies,
            self.amplitude,
        )
        return INCLINATION_MEAN * (node_intensity @ (event_rate * ratio))

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        """The spectral density, the intensity second moment and the diagnostics at ``params``.

        The total merger rate is in observer-frame mergers per second. The only
        diagnostic is ``importance_relative_ess``, ``()``.

        Parameters
        ----------
        params
            Model parameter values.
        second_moment
            Whether to predict the intensity second moment; static.

        Raises
        ------
        ValueError
            If ``second_moment`` is requested and was not prepared.
        """
        event_rate, ratio = self._terms(params)
        moment = None
        if second_moment:
            if self.node_moments is None:
                raise ValueError(
                    "the second moment was not prepared; call "
                    "prepare(second_moment=True) outside transformations"
                )
            moment = INCLINATION_RAW_SECOND_MOMENT * jnp.einsum(
                "z,zkl->kl", event_rate * ratio**2, self.node_moments
            )
        return BackgroundPrediction(
            self._spectral_density(event_rate, ratio),
            moment,
            jnp.sum(event_rate),
            {"importance_relative_ess": self.relative_ess},
        )


jax.tree_util.register_dataclass(
    _CatalogMoments,
    data_fields=[
        "mean_intensity",
        "node_moments",
        "relative_ess",
        "interpolation_index",
        "interpolation_weight",
        "log_reference_frequencies",
        "query_log_frequencies",
        "frequencies",
        "amplitude",
        "redshift",
        "redshift_weights",
        "reference_distance",
    ],
    meta_fields=["rate"],
)


def _static_moments(
    catalog: ReferenceCatalog,
    rate: EventRate,
    frequencies: ArrayLike,
    redshift: GaussLegendre,
    mean_intensity: jax.Array,
    relative_ess: jax.Array,
) -> _CatalogMoments:
    """The parameter-independent state of a catalog background, without a second moment."""
    nodes, quadrature_weights = _redshift_nodes(redshift, catalog.reference_redshift)
    query = _query_log_frequencies(frequencies, nodes, catalog.reference_redshift)
    log_reference = jnp.log(jnp.asarray(catalog.frequencies))
    index, weight = jax.vmap(_interpolation_weights, in_axes=(1, None))(
        query, log_reference
    )
    scale = (1.0 + nodes) / (1.0 + catalog.reference_redshift)
    return _CatalogMoments(
        mean_intensity=mean_intensity,
        node_moments=None,
        relative_ess=relative_ess,
        interpolation_index=index,
        interpolation_weight=weight,
        log_reference_frequencies=log_reference,
        query_log_frequencies=jnp.asarray(query),
        frequencies=jnp.asarray(frequencies, dtype=jnp.float64),
        amplitude=jnp.asarray(scale**4),
        redshift=jnp.asarray(nodes),
        redshift_weights=jnp.asarray(quadrature_weights),
        reference_distance=jnp.asarray(catalog.reference_distance, dtype=jnp.float64),
        rate=rate,
    )


def _weighted_gram(intensity: jax.Array, weights: jax.Array | None) -> jax.Array:
    r""":math:`I\,\mathrm{diag}(w)\,I^T / N` by column scaling, ``(F_ref, F_ref)``."""
    scaled = intensity if weights is None else intensity * weights
    return scaled @ intensity.T / intensity.shape[1]


class CatalogBackground:
    r"""The background of a reference catalog and a fixed target population.

    A :class:`~astrogwb.background.BackgroundModel` whose parameters are those
    of the :class:`~astrogwb.rates.EventRate`: cosmology, propagation and
    merger rate. The intrinsic target is fixed. The first moments are formed
    at construction. A call with ``second_moment=True`` forms the second
    moment on demand; :meth:`prepare` caches it once. Per-source operations,
    such as :meth:`projected_cumulants`, stay on this catalog-backed object,
    while :meth:`prepare` returns a moment-only background.

    The proposal that drew the catalog must cover the target wherever it
    contributes: this is documented, not checked.

    Parameters
    ----------
    catalog
        Reference intensities, intrinsic draws, proposal density and geometry.
    rate
        Observer-frame event rate.
    frequencies
        Observed frequency grid in Hz, ``(F,)``.
    redshift
        Quadrature rule and interval of the redshift integral. The lower edge
        must be at or above the catalog's reference redshift.
    target
        Intrinsic population whose density weights the catalog by
        :math:`\exp(\log p - \log q)`. ``None`` means the target is the
        generating distribution: the weights are one and the density is not
        evaluated.

    Raises
    ------
    ValueError
        If the redshift interval is invalid, or a target is given for a
        catalog built with ``store_log_prob=False``.
    """

    _intensity: jax.Array
    _weights: jax.Array | None
    _moments: _CatalogMoments

    def __init__(
        self,
        catalog: ReferenceCatalog,
        *,
        rate: EventRate,
        frequencies: ArrayLike,
        redshift: GaussLegendre,
        target: Population | None = None,
    ) -> None:
        if target is not None and catalog.proposal_log_prob is None:
            raise ValueError(
                "reweighting needs the proposal density; the catalog was built "
                "with store_log_prob=False"
            )
        intensity = jnp.asarray(catalog.intensity, dtype=jnp.float64)
        num_samples = intensity.shape[1]
        if target is None:
            weights = None
            mean_intensity = jnp.mean(intensity, axis=1)
            effective = jnp.asarray(1.0)
        else:
            log_weights = target.log_prob(catalog.intrinsic) - jnp.asarray(
                catalog.proposal_log_prob, dtype=jnp.float64
            )
            weights = jnp.exp(log_weights)
            mean_intensity = intensity @ weights / num_samples
            effective = relative_ess(log_weights)
        moments = _static_moments(
            catalog, rate, frequencies, redshift, mean_intensity, effective
        )
        object.__setattr__(self, "_intensity", intensity)
        object.__setattr__(self, "_weights", weights)
        object.__setattr__(self, "_moments", moments)

    @property
    def frequencies(self) -> jax.Array:
        """The observed frequency grid in Hz, ``(F,)``."""
        return self._moments.frequencies

    def prepare(self, *, second_moment: bool) -> _CatalogMoments:
        r"""Reduce to a moment-only background, optionally with the second moment.

        The result holds no per-source array. Forming the second moment costs
        :math:`O(F_{\rm ref}^2 N)`, and is skipped when ``second_moment`` is
        false. Call outside transformations.

        Parameters
        ----------
        second_moment
            Whether the result can predict the intensity second moment.
        """
        if not second_moment or self._moments.node_moments is not None:
            return self._moments
        gram = _weighted_gram(self._intensity, self._weights)
        moments = self._moments
        return replace(
            moments,
            node_moments=_node_moments(
                moments.interpolation_index,
                moments.interpolation_weight,
                gram,
                moments.amplitude,
            ),
        )

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        r"""The spectral density, the intensity second moment and the diagnostics at ``params``.

        Without a cached second moment, a request for one forms it inside the
        call, which costs :math:`O(F_{\rm ref}^2 N)` every time.

        Parameters
        ----------
        params
            Model parameter values.
        second_moment
            Whether to predict the intensity second moment; static.
        """
        return self.prepare(second_moment=second_moment)(
            params, second_moment=second_moment
        )

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        r"""The spectral density :math:`S_h` at ``params``, ``(F,)``.

        Parameters
        ----------
        params
            Model parameter values.
        """
        return self._moments.spectral_density(params)

    def projected_cumulants(
        self,
        params: Mapping[str, ArrayLike],
        projectors: ArrayLike,
        *,
        observation_time: ArrayLike,
        orders: tuple[int, ...] = (2, 3),
    ) -> jax.Array:
        r"""Cumulants of a catalog realization projected on a per-source random template.

        A realization over :math:`T` is the compound-Poisson sum
        :math:`\sum_i \beta_i` over its sources, with
        :math:`\beta_i = (2/5)\, \mathbf v_{l_i}^T \mathbf P_i / T`, source
        :math:`i`'s face-on intensity on the observed grid projected on
        ``projectors[l_i]``, its row drawn uniformly per source (a response draw,
        inclination included, folded into the template). Its :math:`n`-th
        cumulant is the expected count times the raw moment,

        .. math::

            \kappa_n = \sum_{z, j} a_{zj}\, \frac{1}{L} \sum_l \beta_{zjl}^n,
            \qquad a_{zj} = \frac{T \kappa^{\rm mean}_z}{q_z} \frac{w_j}{N},

        with :math:`q_z = (d^{\mathrm{ref}}/d_{GW})^2` moved from the counts
        into :math:`\beta`. Along constant rows :math:`\mathbf v` the second
        cumulant is :math:`(2/5)^2 / c_\iota` times :math:`\mathbf v^T X
        \mathbf v / T`, with :math:`X` the intensity second moment and
        :math:`c_\iota` = :data:`~astrogwb.background.importance.spectrum.INCLINATION_RAW_SECOND_MOMENT`:
        a constant template carries no inclination scatter. Costs
        :math:`L Z F_{\rm ref} N`.

        Parameters
        ----------
        params
            Model parameter values.
        projectors
            Per-draw templates :math:`\mathbf v_l` on the observed grid, ``(L, F)``.
        observation_time
            Observation time :math:`T` in years.
        orders
            Cumulant orders, each at least one; static.

        Returns
        -------
        jax.Array
            :math:`\kappa_n` for each of ``orders``, ``(len(orders),)``.
        """
        moments = self._moments
        seconds = years_to_seconds(jnp.asarray(observation_time))
        event_rate, ratio = moments._terms(params)
        num_samples = self._intensity.shape[1]
        weights = (
            jnp.full(num_samples, 1.0 / num_samples)
            if self._weights is None
            else self._weights / num_samples
        )
        counts = (seconds * event_rate)[:, None] * weights
        scale = (INCLINATION_MEAN * ratio * moments.amplitude / seconds)[:, None]

        def pullback(projector: jax.Array) -> jax.Array:
            def node(index: jax.Array, weight: jax.Array) -> jax.Array:
                reference = jnp.zeros(moments.log_reference_frequencies.shape[0])
                reference = reference.at[index].add(weight[:, 0] * projector)
                return reference.at[index + 1].add(weight[:, 1] * projector)

            return jax.vmap(node)(
                moments.interpolation_index, moments.interpolation_weight
            )

        def per_draw(projector: jax.Array) -> jax.Array:
            contributions = scale * (pullback(projector) @ self._intensity)
            return jnp.stack(
                [jnp.sum(counts * contributions**order) for order in orders]
            )

        return jnp.mean(jax.lax.map(per_draw, jnp.asarray(projectors)), axis=0)


def _flatten_background(
    background: CatalogBackground,
) -> tuple[tuple[jax.Array | None, jax.Array | None, _CatalogMoments], None]:
    return (background._intensity, background._weights, background._moments), None


def _unflatten_background(
    _: None, children: tuple[jax.Array | None, jax.Array | None, _CatalogMoments]
) -> CatalogBackground:
    background = object.__new__(CatalogBackground)
    for name, value in zip(("_intensity", "_weights", "_moments"), children):
        object.__setattr__(background, name, value)
    return background


jax.tree_util.register_pytree_node(
    CatalogBackground, _flatten_background, _unflatten_background
)


class ReweightedCatalogBackground:
    r"""The background of a reference catalog reweighted at every parameter point.

    A :class:`~astrogwb.background.BackgroundModel` whose parameters are those
    of the :class:`~astrogwb.rates.EventRate` together with the
    hyperparameters of ``population``. At each call the target is bound to the
    parameters, the catalog's intrinsic draws are scored, and the weights
    :math:`w_i = \exp(\log p - \log q)` form only the requested moments. Its
    predictions equal those of :class:`CatalogBackground` with the fixed target
    ``population(params)``, and share its moment kernels.

    The proposal that drew the catalog must cover the target wherever it
    contributes: this is documented, not checked. Population gradients are
    reliable for a smooth target inside its support. Where a hard support
    boundary moves, the set of contributing sources changes discontinuously.

    The mean needs one density pass, :math:`O(F_{\rm ref} N)`. The dense
    second moment costs :math:`O(F_{\rm ref}^2 N)` at every point, so prefer
    :class:`CatalogBackground` when the intrinsic population is fixed. A
    low-rank alternative is tracked in issue 517.

    Parameters
    ----------
    catalog
        Reference intensities, intrinsic draws, proposal density and geometry.
    rate
        Observer-frame event rate.
    frequencies
        Observed frequency grid in Hz, ``(F,)``.
    redshift
        Quadrature rule and interval of the redshift integral. The lower edge
        must be at or above the catalog's reference redshift.
    population
        Factory of the target intrinsic population from the model parameters,
        such as :func:`astrogwb.populations.coba.bns`. Static: each factory is
        a distinct compilation.

    Raises
    ------
    ValueError
        If the redshift interval is invalid, or the catalog was built with
        ``store_log_prob=False``.
    """

    _intensity: jax.Array
    _intrinsic: Mapping[str, jax.Array]
    _proposal_log_prob: jax.Array
    _moments: _CatalogMoments
    _population: Callable[[Mapping[str, ArrayLike]], Population]

    def __init__(
        self,
        catalog: ReferenceCatalog,
        *,
        rate: EventRate,
        frequencies: ArrayLike,
        redshift: GaussLegendre,
        population: Callable[[Mapping[str, ArrayLike]], Population],
    ) -> None:
        if catalog.proposal_log_prob is None:
            raise ValueError(
                "reweighting needs the proposal density; the catalog was built "
                "with store_log_prob=False"
            )
        intensity = jnp.asarray(catalog.intensity, dtype=jnp.float64)
        moments = _static_moments(
            catalog,
            rate,
            frequencies,
            redshift,
            jnp.zeros(intensity.shape[0]),
            jnp.asarray(1.0),
        )
        object.__setattr__(self, "_intensity", intensity)
        object.__setattr__(
            self,
            "_intrinsic",
            {name: jnp.asarray(value) for name, value in catalog.intrinsic.items()},
        )
        object.__setattr__(
            self,
            "_proposal_log_prob",
            jnp.asarray(catalog.proposal_log_prob, dtype=jnp.float64),
        )
        object.__setattr__(self, "_moments", moments)
        object.__setattr__(self, "_population", population)

    @property
    def frequencies(self) -> jax.Array:
        """The observed frequency grid in Hz, ``(F,)``."""
        return self._moments.frequencies

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        r"""The spectral density, the intensity second moment and the diagnostics at ``params``.

        Parameters
        ----------
        params
            Model parameter values, including the population hyperparameters.
        second_moment
            Whether to predict the intensity second moment, at cost
            :math:`O(F_{\rm ref}^2 N)`; static.
        """
        log_weights = (
            self._population(params).log_prob(self._intrinsic) - self._proposal_log_prob
        )
        weights = jnp.exp(log_weights)
        node_moments = None
        if second_moment:
            moments = self._moments
            node_moments = _node_moments(
                moments.interpolation_index,
                moments.interpolation_weight,
                _weighted_gram(self._intensity, weights),
                moments.amplitude,
            )
        moments = replace(
            self._moments,
            mean_intensity=self._intensity @ weights / self._intensity.shape[1],
            node_moments=node_moments,
            relative_ess=relative_ess(log_weights),
        )
        return moments(params, second_moment=second_moment)

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        r"""The spectral density :math:`S_h` at ``params``, ``(F,)``.

        Parameters
        ----------
        params
            Model parameter values, including the population hyperparameters.
        """
        return self(params).spectral_density


def _flatten_reweighted(
    background: ReweightedCatalogBackground,
) -> tuple[
    tuple[jax.Array, Mapping[str, jax.Array], jax.Array, _CatalogMoments],
    Callable[[Mapping[str, ArrayLike]], Population],
]:
    return (
        background._intensity,
        background._intrinsic,
        background._proposal_log_prob,
        background._moments,
    ), background._population


def _unflatten_reweighted(
    population: Callable[[Mapping[str, ArrayLike]], Population],
    children: tuple[jax.Array, Mapping[str, jax.Array], jax.Array, _CatalogMoments],
) -> ReweightedCatalogBackground:
    background = object.__new__(ReweightedCatalogBackground)
    names = ("_intensity", "_intrinsic", "_proposal_log_prob", "_moments")
    for name, value in zip(names, children):
        object.__setattr__(background, name, value)
    object.__setattr__(background, "_population", population)
    return background


jax.tree_util.register_pytree_node(
    ReweightedCatalogBackground, _flatten_reweighted, _unflatten_reweighted
)
