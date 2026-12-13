r"""The prediction protocol of a stochastic gravitational-wave background model.

For the dominant quadrupole, the cross-power statistics of a detector network
depend on the population through two moments of the source intensity
:math:`I(f)`: the spectral density, which sets the mean,

.. math::

    S_h(f) = 2\mathcal R\,\langle I(f)\rangle,

and the raw intensity second moment

.. math::

    M_2(f, f') = 4\mathcal R\,\langle I(f)\, I(f')\rangle,

which sets the connected (shot-noise) covariance of a catalog realization over an
observation time :math:`T`. Here :math:`\mathcal R` is the total observer-frame
merger rate. The averages run over inclination, polarization, phase, intrinsic
parameters and redshift. A model implements :class:`BackgroundModel` and returns a
:class:`BackgroundPrediction`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, Protocol, cast, runtime_checkable

import jax
from jax.typing import ArrayLike

__all__ = ["BackgroundModel", "BackgroundPrediction"]


class BackgroundPrediction(NamedTuple):
    r"""A background model's moments at one parameter point.

    A field that is ``None`` stays ``None`` at every parameter point of a given
    configuration, so that the pytree structure is stable and one compilation
    serves them all.

    Attributes
    ----------
    spectral_density
        :math:`S_h(f_k) = 2\mathcal R\langle I(f_k)\rangle`, ``(F,)``, in
        :math:`\mathrm{Hz}^{-1}`.
    intensity_second_moment
        :math:`M_2(f_k, f_l) = 4\mathcal R\langle I(f_k)\, I(f_l)\rangle`,
        ``(F, F)``, or ``None`` when it was not requested. A raw moment, not a
        covariance: it includes the count fluctuations. Per unit time, in
        :math:`S_h^2` seconds, and symmetric positive semidefinite up to
        round-off.
    total_merger_rate
        The observer-frame merger rate :math:`\mathcal R` in mergers per second,
        ``()``, or ``None`` when the model does not predict it.
    diagnostics
        Scalar diagnostics, with the same keys at every parameter point.
    """

    spectral_density: jax.Array
    intensity_second_moment: jax.Array | None
    total_merger_rate: jax.Array | None
    diagnostics: Mapping[str, jax.Array]


class BackgroundModel(Protocol):
    """A quadrupole background model.

    Implementations are JAX pytrees whose arrays are leaves, either a
    registered dataclass or a :class:`jax.tree_util.Partial` of a module-level
    function, so that one compilation serves every model of the same structure
    and shapes. A mean-only model returns a prediction with
    ``intensity_second_moment=None`` and needs no catalog or merger rate.

    """

    @property
    def frequencies(self) -> jax.Array:
        """The frequency grid of the prediction, ``(F,)``, in Hz."""
        ...

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        """The moments at ``params``.

        Parameters
        ----------
        params
            Model parameter values.
        second_moment
            Whether to predict the intensity second moment; static. A model that
            cannot raises an error and never substitutes a zero covariance.
        """
        ...

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        """The spectral density alone at ``params``, ``(F,)``.

        Parameters
        ----------
        params
            Model parameter values.
        """
        ...


@runtime_checkable
class _Preparable(Protocol):
    """A model that caches its moments before use, outside transformations."""

    def prepare(self, *, second_moment: bool) -> BackgroundModel: ...


@dataclass(frozen=True)
class _PreparedBackground[M: BackgroundModel]:
    """A background with its moment request bound statically."""

    background: M
    second_moment: bool

    @property
    def frequencies(self) -> jax.Array:
        return self.background.frequencies

    def __call__(self, params: Mapping[str, ArrayLike]) -> BackgroundPrediction:
        prediction = self.background(params, second_moment=self.second_moment)
        if self.second_moment and prediction.intensity_second_moment is None:
            raise ValueError(
                f"{type(self.background).__name__} does not predict the intensity "
                "second moment"
            )
        return prediction


jax.tree_util.register_dataclass(
    _PreparedBackground,
    data_fields=["background"],
    meta_fields=["second_moment"],
)


def _prepare_background[M: BackgroundModel](
    background: M, *, second_moment: bool
) -> _PreparedBackground[M]:
    """Bind the moment request of a background model.

    The request is a static field of the returned pytree, so a jitted caller
    compiles once per request and a model never sees a traced flag. A model
    with a ``prepare(second_moment=...)`` method is replaced by what that
    returns, so it caches the requested moments once, here.

    Parameters
    ----------
    background
        The background model.
    second_moment
        Whether predictions include the intensity second moment. A model that
        returns none fails when called, rather than yielding a zero covariance.

    Returns
    -------
    _PreparedBackground
        A pytree with ``frequencies`` and ``__call__(params)`` returning a
        :class:`BackgroundPrediction`.
    """
    if isinstance(background, _Preparable):
        background = cast("M", background.prepare(second_moment=second_moment))
    return _PreparedBackground(background, second_moment)
