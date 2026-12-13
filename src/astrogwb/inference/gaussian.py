r"""Gaussian experiments for the stacked per-pair cross powers.

The data are the cross powers :math:`d_{ab,k}` of every distinct detector pair
and frequency bin a network measures, flattened pair-major and restricted to
the entries it counts, ``(D,)``. Their mean is :math:`\gamma_{ab}(f_k) S_h(f_k)`
and their covariance (the paper's segment-averaged covariance) is

.. math::

    C_{ab,k;\,cd,l} = \delta_{ab,cd}\,\delta_{kl}\,\sigma_{ab,k}^2
        + \frac{1}{T}\left[4\mathcal R\langle I_k I_l\rangle\right]
        \Gamma^c_{ab,k;\,cd,l},
    \qquad
    \Gamma^c = \Gamma^{II} + \frac{\Gamma^{QQ} + \Gamma^{UU}}{71}
        + \frac{69}{71}\Gamma^{VV},

with :math:`4\mathcal R\langle I_k I_l\rangle` the intensity second moment of a
:class:`~astrogwb.background.BackgroundModel`, which depends on the
parameters, and :math:`\Gamma^c` the quadrupole's combination
(:data:`~astrogwb.waveform.intensity.QUADRUPOLE_STOKES_WEIGHTS`) of the
network's generalized ORFs
(:func:`~astrogwb.detector.generalized_overlap_reduction_function`) in the
units of the normalized isotropic ORF, which does not.

An experiment holds no observations. ``experiment(params)`` is a NumPyro
distribution over one stacked cross-power vector: its ``log_prob`` scores
observations, its ``sample`` draws Gaussian mocks of the same layout.
:class:`DenseGaussianExperiment` has the full covariance, and its
:meth:`~DenseGaussianExperiment.covariance_components` split :math:`C` into
the paper's detector-noise, count, intensity, linear- and circular-polarization
terms. :class:`DiagonalGaussianExperiment` is its limit without shot noise, the
diagonal detector noise alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.typing import ArrayLike

from astrogwb.background.model import (
    BackgroundModel,
    BackgroundPrediction,
    _prepare_background,
    _PreparedBackground,
)
from astrogwb.detector import (
    NORMALIZED_ORF_SCALE,
    Network,
    generalized_overlap_reduction_function,
    network_overlap_reduction_function,
    network_pairs,
    pair_cross_power_std,
)
from astrogwb.utils import PairName, stack_pairs, unstack_pairs, years_to_seconds
from astrogwb.waveform.intensity import QUADRUPOLE_STOKES_WEIGHTS, StokesPair

__all__ = ["DenseGaussianExperiment", "DiagonalGaussianExperiment"]

#: The generalized ORFs the quadrupole weights, the ones a dense experiment keeps.
_WEIGHTED_PAIRS: tuple[StokesPair, ...] = tuple(QUADRUPOLE_STOKES_WEIGHTS)

#: The generalized ORFs behind each Stokes term of the connected covariance.
_INTENSITY_PAIRS: tuple[StokesPair, ...] = ("II",)
_LINEAR_PAIRS: tuple[StokesPair, ...] = ("QQ", "UU")
_CIRCULAR_PAIRS: tuple[StokesPair, ...] = ("VV",)


def _stokes_sum(
    orfs: Mapping[StokesPair, jax.Array],
    pairs: Sequence[StokesPair] = _WEIGHTED_PAIRS,
) -> jax.Array:
    r""":math:`\sum_{\mu\nu} w_{\mu\nu} \Gamma^{\mu\nu}` over ``pairs``, with the quadrupole's weights."""
    return jnp.sum(
        jnp.stack([QUADRUPOLE_STOKES_WEIGHTS[pair] * orfs[pair] for pair in pairs]),
        axis=0,
    )


def _weighted_orfs[T](orfs: Mapping[StokesPair, T]) -> dict[StokesPair, T]:
    """The generalized ORFs of ``orfs`` the quadrupole weights.

    Raises
    ------
    ValueError
        If one of them is missing.
    """
    missing = [pair for pair in _WEIGHTED_PAIRS if pair not in orfs]
    if missing:
        raise ValueError(
            f"the dense experiment needs the generalized ORFs {list(_WEIGHTED_PAIRS)}; "
            f"missing {missing}"
        )
    return {pair: orfs[pair] for pair in _WEIGHTED_PAIRS}


def _scaled_orfs(
    orfs: Mapping[StokesPair, ArrayLike], shape: tuple[int, ...]
) -> dict[StokesPair, np.ndarray]:
    """``orfs`` in the units of the per-pair data, each checked against ``shape``."""
    scaled = {}
    for pair, values in orfs.items():
        values = np.asarray(values)
        if values.shape != shape:
            raise ValueError(
                f"the generalized ORF {pair!r} has shape {values.shape}, not "
                f"{shape} for this network and frequency grid"
            )
        scaled[pair] = NORMALIZED_ORF_SCALE**2 * values
    return scaled


@dataclass(frozen=True)
class _Network:
    r"""One detector network, on the entries it counts.

    Attributes
    ----------
    keep
        Pair-major indices of the counted entries into the ``(P, F)`` grid,
        ``(D,)``.
    bins
        The frequency index of every counted entry, ``(D,)``.
    scale
        Detector-noise standard deviation :math:`\sigma_{ab,k}`, ``(D,)``.
    pair_overlap
        Isotropic ORF :math:`\gamma_{ab}(f_k)`, the gain from the spectral
        density to each entry's mean, ``(D,)``.
    observation_seconds
        Observation time :math:`T` in seconds, ``()``.
    pairs
        The sorted name pair of every pair, in the data's order.
    num_bins
        The frequency grid size :math:`F`.
    """

    keep: jax.Array
    bins: jax.Array
    scale: jax.Array
    pair_overlap: jax.Array
    observation_seconds: jax.Array
    pairs: tuple[PairName, ...]
    num_bins: int

    @classmethod
    def from_leaves(
        cls,
        *,
        scale: ArrayLike,
        pair_overlap: ArrayLike,
        observation_seconds: float,
        pairs: Sequence[PairName],
        mask: ArrayLike | None = None,
    ) -> Self:
        """A network from its ``(P, F)`` leaves, keeping the finite, unmasked entries.

        Call outside JAX transformations: the kept set fixes the shapes.

        Parameters
        ----------
        scale
            Detector-noise standard deviation, ``(P, F)``, infinite out of band.
        pair_overlap
            Isotropic ORF of every pair, ``(P, F)``.
        observation_seconds
            Observation time in seconds.
        pairs
            The sorted name pair of every pair, ``(P,)``.
        mask
            Boolean, ``(P, F)``, of the entries to count; ``None`` counts all
            with finite noise.
        """
        scale = np.asarray(scale, dtype=np.float64)
        num_bins = scale.shape[1]
        counted = np.isfinite(scale)
        if mask is not None:
            counted &= np.asarray(mask, dtype=bool)
        keep = np.flatnonzero(counted)
        return cls(
            keep=jnp.asarray(keep),
            bins=jnp.asarray(keep % num_bins),
            scale=jnp.asarray(scale.reshape(-1)[keep]),
            pair_overlap=jnp.asarray(np.asarray(pair_overlap).reshape(-1)[keep]),
            observation_seconds=jnp.asarray(observation_seconds, dtype=float),
            pairs=tuple(pairs),
            num_bins=num_bins,
        )

    def compress(self, values: ArrayLike) -> jax.Array:
        """``(..., P, F)`` per-pair values on the counted entries, ``(..., D)``."""
        values = jnp.asarray(values)
        flat = jnp.reshape(values, (*values.shape[:-2], -1))
        return flat[..., self.keep]

    def expand(self, vector: ArrayLike) -> dict[PairName, jax.Array]:
        """``(..., D)`` counted values as pair-keyed ``(..., F)`` arrays, ``NaN`` elsewhere."""
        vector = jnp.asarray(vector)
        flat = jnp.full((*vector.shape[:-1], len(self.pairs) * self.num_bins), jnp.nan)
        grid = (
            flat.at[..., self.keep]
            .set(vector)
            .reshape(*vector.shape[:-1], len(self.pairs), self.num_bins)
        )
        return unstack_pairs(grid, self.pairs)

    def restrict(self, values: ArrayLike) -> jax.Array:
        """``(P, F, P, F)`` pair-pair values on the counted entries, ``(D, D)``.

        Call outside JAX transformations.
        """
        size = len(self.pairs) * self.num_bins
        flat = np.reshape(np.asarray(values), (size, size))
        keep = np.asarray(self.keep)
        return jnp.asarray(flat[np.ix_(keep, keep)])

    def stack(self, values: Mapping[PairName, ArrayLike]) -> jax.Array:
        """Pair-keyed ``(..., F)`` arrays in the data's pair order, ``(..., P, F)``.

        Raises
        ------
        ValueError
            If the keys are not exactly the pairs, or the arrays do not share
            a shape ending in the frequency grid size.
        """
        stacked = stack_pairs(values, self.pairs)
        if stacked.shape[-1] != self.num_bins:
            raise ValueError(
                f"per-pair arrays must share a shape (..., {self.num_bins}), "
                f"got {stacked.shape[:-2] + stacked.shape[-1:]}"
            )
        return stacked

    @property
    def mask(self) -> np.ndarray:
        """The counted entries as a boolean ``(P, F)`` grid."""
        counted = np.zeros(len(self.pairs) * self.num_bins, dtype=bool)
        counted[np.asarray(self.keep)] = True
        return counted.reshape(len(self.pairs), self.num_bins)


jax.tree_util.register_dataclass(
    _Network,
    data_fields=[
        "keep",
        "bins",
        "scale",
        "pair_overlap",
        "observation_seconds",
    ],
    meta_fields=["pairs", "num_bins"],
)


def _expected_data(prediction: BackgroundPrediction, network: _Network) -> jax.Array:
    r"""The mean :math:`\gamma_{ab}(f_k) S_h(f_k)` on the counted entries, ``(D,)``."""
    if prediction.spectral_density.shape != (network.num_bins,):
        raise ValueError(
            f"the spectral density has shape {prediction.spectral_density.shape}, "
            f"not the likelihood's frequency grid ({network.num_bins},)"
        )
    return network.pair_overlap * prediction.spectral_density[network.bins]


def _catalog_covariance(
    prediction: BackgroundPrediction, network: _Network, overlap: jax.Array
) -> jax.Array:
    r"""The connected covariance :math:`[4\mathcal R\langle I_k I_l\rangle]\,\Gamma / T`, ``(D, D)``.

    ``overlap`` is :math:`\Gamma` on the counted entries: the connected
    overlap, or one Stokes term of it.
    """
    moment = prediction.intensity_second_moment
    if moment is None:
        raise ValueError("the model predicted no intensity second moment")
    if moment.shape != (network.num_bins,) * 2:
        raise ValueError(
            f"the intensity second moment has shape {moment.shape}, not "
            f"{(network.num_bins,) * 2}"
        )
    covariance = (
        moment[network.bins][:, network.bins] * overlap / network.observation_seconds
    )
    # Symmetric to round-off only; made exact for the Cholesky downstream.
    return 0.5 * (covariance + covariance.T)


def _resolve(
    network: Network,
    frequencies: np.ndarray,
    observation_time: float,
    mask: Mapping[PairName, ArrayLike] | None,
) -> _Network:
    """Prepare the network arrays on the entries it counts."""
    pairs = network_pairs(network)
    scale = pair_cross_power_std(frequencies, network, observation_time)
    counted = np.isfinite(scale)
    if mask is not None:
        counted &= np.asarray(stack_pairs(mask, pairs), dtype=bool)
    return _Network.from_leaves(
        scale=scale,
        pair_overlap=network_overlap_reduction_function(frequencies, network),
        observation_seconds=years_to_seconds(observation_time),
        pairs=pairs,
        mask=counted,
    )


class _GaussianExperiment[M: BackgroundModel, L: dist.Distribution]:
    """The parts the Gaussian experiments share; subclasses build the law.

    Attributes
    ----------
    background
        The background model with its moment request bound, called as
        ``background(params)``.
    """

    #: Whether the background is asked for the intensity second moment.
    _second_moment: ClassVar[bool]

    background: _PreparedBackground[M]
    _network: _Network

    def _assign(
        self, background: M | _PreparedBackground[M], network: _Network
    ) -> None:
        if not isinstance(background, _PreparedBackground):
            background = _prepare_background(
                background, second_moment=self._second_moment
            )
        self.background = background
        self._network = network

    @property
    def frequencies(self) -> jax.Array:
        """The observed frequency grid in Hz, ``(F,)``."""
        return self.background.frequencies

    @property
    def pairs(self) -> tuple[PairName, ...]:
        """The sorted name pair of every pair, in the data's order."""
        return self._network.pairs

    @property
    def mask(self) -> np.ndarray:
        """The counted entries, boolean ``(P, F)``.

        The user mask without the entries of infinite detector noise.
        """
        return self._network.mask

    def pack(self, data: Mapping[PairName, ArrayLike]) -> jax.Array:
        """Stack pair-keyed ``(..., F)`` arrays on the counted entries, ``(..., D)``.

        Parameters
        ----------
        data
            One array per pair, sharing leading axes.
        """
        return self._network.compress(self._network.stack(data))

    def unpack(self, vector: ArrayLike) -> dict[PairName, jax.Array]:
        """Pair-keyed ``(..., F)`` arrays of ``vector``, ``(..., D)``, with ``NaN`` in masked bins.

        Parameters
        ----------
        vector
            Values on the counted entries.
        """
        return self._network.expand(vector)

    def distribution(self, prediction: BackgroundPrediction) -> L:
        """The law of one cross-power vector given an existing ``prediction``."""
        raise NotImplementedError

    def __call__(self, params: Mapping[str, ArrayLike]) -> L:
        """The law of one cross-power vector, ``(D,)``, at ``params``.

        Exactly ``experiment.distribution(experiment.background(params))``.

        Parameters
        ----------
        params
            Model parameter values.
        """
        return self.distribution(self.background(params))


@jax.tree_util.register_pytree_node_class
class DiagonalGaussianExperiment[M: BackgroundModel](
    _GaussianExperiment[M, dist.Independent]
):
    r"""One network's cross powers with detector noise alone.

    The limit of :class:`DenseGaussianExperiment` without shot noise: the
    covariance is the diagonal :math:`\sigma_{ab,k}^2`, and the law is
    ``Normal(mean, scale).to_event(1)``.

    A pytree: the background, the network's arrays are traced, so one
    compilation serves every model and network of the same structure and
    shapes. Building one is done once outside JAX transformations.

    Parameters
    ----------
    background
        The background model, on the observed frequency grid.
    network
        Detectors keyed by name.
    observation_time
        Observation time :math:`T` in Julian years.
    mask
        Boolean ``(F,)`` per sorted pair, of the entries to count; entries
        with infinite detector noise are never counted.
    """

    _second_moment: ClassVar[bool] = False

    def __init__(
        self,
        background: M,
        network: Network,
        *,
        observation_time: float,
        mask: Mapping[PairName, ArrayLike] | None = None,
    ) -> None:
        frequencies = np.asarray(background.frequencies, dtype=float)
        self._assign(background, _resolve(network, frequencies, observation_time, mask))

    @classmethod
    def _from_network(cls, background: M, network: _Network) -> Self:
        """An experiment on a prebuilt network."""
        experiment = object.__new__(cls)
        experiment._assign(background, network)
        return experiment

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return (self.background, self._network), None

    @classmethod
    def tree_unflatten(cls, _aux: None, children: tuple[Any, ...]) -> Self:
        # Rebuilt without __init__: tracing must not reload the network.
        return cls._from_network(*children)

    def distribution(self, prediction: BackgroundPrediction) -> dist.Independent:
        mean = _expected_data(prediction, self._network)
        return dist.Normal(mean, self._network.scale).to_event(1)


@jax.tree_util.register_pytree_node_class
class DenseGaussianExperiment[M: BackgroundModel](
    _GaussianExperiment[M, dist.MultivariateNormal]
):
    r"""One network's cross powers with the full shot-noise covariance.

    The law is ``MultivariateNormal(mean, scale_tril=L)``, with one Cholesky
    factor per parameter point that scores every observation.

    A pytree: the background, the network's arrays and the generalized ORFs
    are traced, so one compilation serves every model and network of the same
    structure and shapes. Building one is the expensive part, done once
    outside JAX transformations.

    Parameters
    ----------
    background
        The background model, on the observed frequency grid; it must predict
        the intensity second moment.
    network
        Detectors keyed by name.
    observation_time
        Observation time :math:`T` in Julian years.
    mask
        Boolean ``(F,)`` per sorted pair, of the entries to count; entries
        with infinite detector noise are never counted.
    key
        Random key of the generalized ORFs' sky draws; a fixed key by
        default.
    num_draws
        Number of sky draws of the generalized ORFs; ``2**15`` by default.
    generalized_orfs
        Precomputed generalized ORFs, as returned by
        :func:`~astrogwb.detector.generalized_overlap_reduction_function` for
        this network's detectors and the frequency grid (each ``(P, F, P, F)``,
        unmasked, not rescaled), which spare the sky draws; one set serves any
        mask or model. Those the quadrupole does not weight are dropped.
        Mutually exclusive with ``key`` and ``num_draws``.

    Raises
    ------
    ValueError
        If ``generalized_orfs`` is passed with ``key`` or ``num_draws``, lacks
        one of the quadrupole's weighted ORFs, or does not match the network
        and frequency grid.
    """

    _second_moment: ClassVar[bool] = True

    _orfs: dict[StokesPair, jax.Array]

    def __init__(
        self,
        background: M,
        network: Network,
        *,
        observation_time: float,
        mask: Mapping[PairName, ArrayLike] | None = None,
        key: jax.Array | None = None,
        num_draws: int | None = None,
        generalized_orfs: Mapping[StokesPair, ArrayLike] | None = None,
    ) -> None:
        frequencies = np.asarray(background.frequencies, dtype=float)
        resolved = _resolve(network, frequencies, observation_time, mask)
        if generalized_orfs is None:
            generalized_orfs = generalized_overlap_reduction_function(
                jax.random.key(0) if key is None else key,
                2**15 if num_draws is None else num_draws,
                frequencies,
                network,
                components=_WEIGHTED_PAIRS,
            )
        elif key is not None or num_draws is not None:
            raise ValueError(
                "key and num_draws set the sky draws of the generalized "
                "ORFs; do not pass them with generalized_orfs"
            )
        scaled = _scaled_orfs(
            _weighted_orfs(generalized_orfs),
            (len(resolved.pairs), resolved.num_bins) * 2,
        )
        self._assign_orfs(
            background,
            resolved,
            {pair: resolved.restrict(values) for pair, values in scaled.items()},
        )

    def _assign_orfs(
        self,
        background: M | _PreparedBackground[M],
        network: _Network,
        orfs: dict[StokesPair, jax.Array],
    ) -> None:
        self._assign(background, network)
        self._orfs = orfs

    @classmethod
    def _from_network(
        cls, background: M, network: _Network, orfs: Mapping[StokesPair, jax.Array]
    ) -> Self:
        """An experiment on a prebuilt network, with ORFs on its counted entries.

        ``orfs`` are in the units of the per-pair data, each ``(D, D)``; those
        the quadrupole does not weight are dropped.
        """
        experiment = object.__new__(cls)
        experiment._assign_orfs(background, network, _weighted_orfs(orfs))
        return experiment

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return (self.background, self._network, self._orfs), None

    @classmethod
    def tree_unflatten(cls, _aux: None, children: tuple[Any, ...]) -> Self:
        # Rebuilt without __init__: tracing must not reload the network or
        # redraw the generalized ORFs.
        return cls._from_network(*children)

    @property
    def masked_generalized_orfs(self) -> Mapping[StokesPair, jax.Array]:
        r"""The generalized ORFs :math:`\Gamma^{\mu\nu}` the quadrupole weights.

        Keyed ``II``, ``QQ``, ``UU`` and ``VV``, each ``(D, D)`` on the
        counted entries, in the units of the per-pair data.
        """
        return self._orfs

    @property
    def connected_overlap(self) -> jax.Array:
        r"""The connected overlap :math:`\Gamma^c` on the counted entries, ``(D, D)``."""
        return _stokes_sum(self._orfs)

    def covariance_components(
        self, prediction: BackgroundPrediction
    ) -> dict[str, jax.Array]:
        r"""The terms of the covariance of ``prediction``, each ``(D, D)``.

        .. math::

            C = \Sigma^g + \Sigma^{c,{\rm count}} + \Sigma^{c,{\rm int}}
                + \Sigma^{c,{\rm lin}} + \Sigma^{c,{\rm circ}},

        keyed ``detector``, ``count``, ``intensity``, ``linear`` and
        ``circular``. The count term is the covariance of the expected data
        conditioned on the event count,

        .. math::

            \Sigma^{c,{\rm count}}_{ab,k;\,cd,l}
                = \frac{\gamma_{ab}(f_k) S_h(f_k)\,\gamma_{cd}(f_l) S_h(f_l)}
                    {\mathcal R T},

        and the intensity term the Stokes-I connected covariance less it.

        Parameters
        ----------
        prediction
            A prediction of the experiment's background, with its second moment.

        Raises
        ------
        ValueError
            If the prediction has no merger rate or no second moment.
        """
        if prediction.total_merger_rate is None:
            raise ValueError(
                "the count term needs the model to predict its merger rate"
            )
        mean = _expected_data(prediction, self._network)
        seconds = self._network.observation_seconds
        count = jnp.outer(mean, mean) / (prediction.total_merger_rate * seconds)

        def term(pairs: Sequence[StokesPair]) -> jax.Array:
            return _catalog_covariance(
                prediction, self._network, _stokes_sum(self._orfs, pairs)
            )

        return {
            "detector": jnp.diag(self._network.scale**2),
            "count": count,
            "intensity": term(_INTENSITY_PAIRS) - count,
            "linear": term(_LINEAR_PAIRS),
            "circular": term(_CIRCULAR_PAIRS),
        }

    def distribution(self, prediction: BackgroundPrediction) -> dist.MultivariateNormal:
        mean = _expected_data(prediction, self._network)
        covariance = _catalog_covariance(
            prediction, self._network, self.connected_overlap
        ) + jnp.diag(self._network.scale**2)
        return dist.MultivariateNormal(mean, scale_tril=jnp.linalg.cholesky(covariance))
