"""Reference catalogs of compact-binary waveform intensities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from pydantic import BaseModel

from astrogwb.cosmology import gw_distance_ratio, luminosity_distance
from astrogwb.populations._handlers import Sampling
from astrogwb.populations._types import Parameters
from astrogwb.populations.model import Population
from astrogwb.waveform.base import WaveformGenerator

__all__ = ["ReferenceCatalog"]


_INCLINATION_SITE = "inclination"

# Face-on, in radians.
_REFERENCE_INCLINATION = 0.0

# Dominant-quadrupole, aligned-spin models: the analytic inclination average and
# redshift rescaling do not hold for higher modes or precession.
_REFERENCE_APPROXIMANTS = frozenset(
    {
        "AnalyticInspiral",
        "TaylorF2",
        "IMRPhenomD",
        "IMRPhenomD_NRTidalv2",
        "IMRPhenomXAS",
        "IMRPhenomXAS_NRTidalv3",
    }
)


def _require_quadrupole_waveform(generator: WaveformGenerator) -> None:
    """Restrict analytic inclination conversion to supported quadrupole models."""
    if generator.config.approximant not in _REFERENCE_APPROXIMANTS:
        raise ValueError(
            "reference integration requires a supported dominant-quadrupole, "
            "aligned-spin approximant; higher modes and precession are unsupported"
        )


_LUMINOSITY_DISTANCE = "luminosity_distance"
_REDSHIFT = "redshift"
_RESERVED_COLUMNS = frozenset({_INCLINATION_SITE, _LUMINOSITY_DISTANCE, _REDSHIFT})

# Bump when the stored layout changes. Older files must be regenerated.
FORMAT_VERSION = 2


@dataclass(frozen=True)
class ReferenceCatalog:
    """Waveform intensities at one distance and redshift.

    Reference waveforms are face-on, quasi-circular, and aligned-spin with
    only the dominant quadrupole mode. Intrinsic columns exclude redshift,
    luminosity distance, and inclination.

    Attributes
    ----------
    frequencies
        Positive, increasing reference frequency grid in Hz, shape
        ``(F_ref,)``. Cover the redshifted query frequencies through the
        waveform's nonzero support.
    intensity
        Sum of the squared polarization amplitudes, shape ``(F_ref, N)``: the
        transpose of :meth:`~astrogwb.waveform.WaveformGenerator.intensity`.
    intrinsic
        Source-frame intrinsic columns, in intensity column order.
    proposal_log_prob
        Finite joint log density of each draw under the proposal, shape
        ``(N,)``, or ``None`` when the catalog was built without it. Use the
        same variables and measure as the target log density. A catalog
        without it cannot be reweighted.
    reference_redshift
        Redshift at which all reference waveforms were generated.
    reference_distance
        Positive gravitational-wave luminosity distance in Mpc used for the
        waveforms.
    """

    frequencies: ArrayLike
    intensity: ArrayLike
    intrinsic: Mapping[str, ArrayLike]
    proposal_log_prob: ArrayLike | None
    reference_redshift: float
    reference_distance: float

    @property
    def num_samples(self) -> int:
        """Number of draws, read from the source axis of ``intensity``."""
        return int(np.shape(self.intensity)[1])

    @classmethod
    def from_population(
        cls,
        proposal: Population,
        generator: WaveformGenerator,
        *,
        key: jax.Array,
        num_samples: int,
        sampling: Sampling = "random",
        reference_redshift: float,
        parameters: Parameters,
        store_log_prob: bool = True,
        chunk_size: int | None = None,
    ) -> ReferenceCatalog:
        """Draw sources from ``proposal`` and generate their reference intensity.

        The reference geometry is bound here, independently of any later
        target parameters. Every column of the proposal, stochastic or
        deterministic, is stored, and the proposal density is its full joint
        density over the stochastic columns, which is the measure a full-joint
        target must use.

        Parameters
        ----------
        proposal
            Intrinsic population to draw from. It must not declare redshift,
            luminosity distance or inclination columns.
        generator
            Waveform generator, as in :meth:`from_samples`.
        key
            JAX random key.
        num_samples
            Number of sources; a power of two for ``"sobol"``.
        sampling
            ``"random"`` or ``"sobol"``.
        reference_redshift
            Redshift all waveforms are generated at.
        parameters
            Reference cosmology and propagation values; must carry ``H0`` and
            ``Omega_m``. ``xi_0`` and ``xi_n`` are optional.
        store_log_prob
            Keep the per-source proposal log density, which reweighting needs.
            When false, no density is evaluated and the catalog supports only
            direct expectations.
        chunk_size
            Number of sources per chunk.

        Returns
        -------
        ReferenceCatalog
            The catalog.

        Raises
        ------
        ValueError
            If the proposal draws a reserved column or the approximant is
            unsupported.
        """
        if store_log_prob:
            samples, log_prob = proposal.sample_and_log_prob(
                key, num_samples, sampling=sampling
            )
        elif sampling == "sobol":
            samples, log_prob = proposal.sample_qmc(key, num_samples), None
        else:
            samples, log_prob = proposal.sample(key, num_samples), None
        return cls.from_samples(
            generator,
            samples,
            intrinsic_sites=list(samples),
            proposal_log_prob=log_prob,
            reference_redshift=reference_redshift,
            parameters=parameters,
            chunk_size=chunk_size,
        )

    @classmethod
    def from_samples(
        cls,
        generator: WaveformGenerator,
        samples: Mapping[str, ArrayLike],
        *,
        intrinsic_sites: Sequence[str],
        proposal_log_prob: ArrayLike | None,
        reference_redshift: float,
        parameters: Parameters,
        chunk_size: int | None = None,
    ) -> ReferenceCatalog:
        """Place intrinsic ``samples`` at a reference redshift and generate their intensity.

        ``samples`` holds one ``(N,)`` column per intrinsic site, drawn by the
        caller from the proposal, and is not modified. The waveforms are
        generated face-on at ``reference_redshift``, at the gravitational-wave
        luminosity distance of that redshift: the cosmological distance times the
        modified-propagation ratio when ``xi_0`` is in ``parameters``. No
        extrinsic parameters are used. ``chunk_size`` is
        :meth:`~astrogwb.waveform.WaveformGenerator.intensity`'s.

        Parameters
        ----------
        generator
            Waveform generator. Its approximant must be a supported
            dominant-quadrupole, aligned-spin one.
        samples
            Source columns by name, each ``(N,)``.
        intrinsic_sites
            Names of the columns of ``samples`` the importance weights are
            evaluated on. Must exclude redshift, luminosity distance and
            inclination.
        proposal_log_prob
            Joint log density of each draw under the proposal, shape ``(N,)``,
            over ``intrinsic_sites``; ``None`` for a catalog that cannot be
            reweighted.
        reference_redshift
            Redshift all waveforms are generated at.
        parameters
            Must carry ``H0`` and ``Omega_m``; ``xi_0`` and ``xi_n`` are optional.
        chunk_size
            Number of sources per chunk.

        Raises
        ------
        ValueError
            If the approximant is unsupported, ``intrinsic_sites`` names a
            reserved or missing column, or ``proposal_log_prob`` is not ``(N,)``.
        """
        # ripplegw enables x64 only lazily, once a generator runs.
        jax.config.update("jax_enable_x64", True)
        _require_quadrupole_waveform(generator)
        reserved = _RESERVED_COLUMNS
        if reserved & set(intrinsic_sites):
            raise ValueError(
                f"intrinsic_sites must exclude {sorted(reserved)}; "
                f"got {sorted(reserved & set(intrinsic_sites))}"
            )
        columns = {name: np.asarray(values) for name, values in samples.items()}
        if missing := set(intrinsic_sites) - columns.keys():
            raise ValueError(f"intrinsic_sites missing from samples: {sorted(missing)}")
        num_samples = len(next(iter(columns.values())))
        log_prob = None if proposal_log_prob is None else np.asarray(proposal_log_prob)
        if log_prob is not None and log_prob.shape != (num_samples,):
            raise ValueError(
                f"proposal_log_prob must have shape ({num_samples},), got {log_prob.shape}"
            )
        distance = float(
            luminosity_distance(
                reference_redshift, parameters["H0"], parameters["Omega_m"]
            )
            * gw_distance_ratio(reference_redshift, parameters)
        )
        columns[_INCLINATION_SITE] = np.full(num_samples, _REFERENCE_INCLINATION)
        columns[_REDSHIFT] = np.full(num_samples, reference_redshift)
        columns[_LUMINOSITY_DISTANCE] = np.full(num_samples, distance)
        generator.check_sources(columns)
        # Fuse eager waveform generation to avoid retaining its intermediates.
        generate = jax.jit(partial(generator.intensity, chunk_size=chunk_size))
        return cls(
            frequencies=np.asarray(generator.frequencies),
            intensity=np.asarray(generate(columns)).T,
            intrinsic={name: columns[name] for name in intrinsic_sites},
            proposal_log_prob=log_prob,
            reference_redshift=reference_redshift,
            reference_distance=distance,
        )

    def take(self, n: int) -> ReferenceCatalog:
        """The first ``n`` draws, as a catalog.

        Parameters
        ----------
        n
            Number of draws to keep, at most the catalog's.

        Returns
        -------
        ReferenceCatalog
            A catalog whose per-draw arrays (``intensity``, ``intrinsic`` and
            ``proposal_log_prob``) are cut to ``n`` draws.

        Raises
        ------
        ValueError
            If ``n`` is negative or exceeds the number of draws.
        """
        size = self.num_samples
        if not 0 <= n <= size:
            raise ValueError(f"cannot take {n} draws from a catalog of {size}")
        return replace(
            self,
            intensity=jnp.asarray(self.intensity)[:, :n],
            intrinsic={
                name: jnp.asarray(column)[:n] for name, column in self.intrinsic.items()
            },
            proposal_log_prob=(
                None
                if self.proposal_log_prob is None
                else jnp.asarray(self.proposal_log_prob)[:n]
            ),
        )

    def write(self, path: str | Path, metadata: BaseModel, **io_kwargs: Any) -> Path:
        """Write the catalog and the metadata that produced it, atomically.

        A thin wrapper of :func:`astrogwb.utils.io.write`, which needs the
        ``io`` extra. The file records the catalog format version.

        Parameters
        ----------
        path
            File path.
        metadata
            Metadata describing how the catalog was made.
        **io_kwargs
            Passed to :func:`astrogwb.utils.io.write` (``seed``, ``batch_size``).

        Returns
        -------
        pathlib.Path
            The file written.
        """
        from astrogwb.utils.io import write

        tree: dict[str, Any] = {
            "frequencies": np.asarray(self.frequencies),
            "intensity": np.asarray(self.intensity),
            "intrinsic": {
                name: np.asarray(column) for name, column in self.intrinsic.items()
            },
            "reference_redshift": np.float64(self.reference_redshift),
            "reference_distance": np.float64(self.reference_distance),
            "format_version": np.int64(FORMAT_VERSION),
        }
        if self.proposal_log_prob is not None:
            tree["proposal_log_prob"] = np.asarray(self.proposal_log_prob)
        return write(path, tree, metadata, **io_kwargs)

    @classmethod
    def read[M: BaseModel](
        cls, path: str | Path, metadata_type: type[M]
    ) -> tuple[ReferenceCatalog, M]:
        """Read a catalog written by :meth:`write`.

        Parameters
        ----------
        path
            File path.
        metadata_type
            Pydantic model that validates the recorded metadata.

        Returns
        -------
        ReferenceCatalog
            The catalog, with NumPy array fields.
        M
            The metadata it was written with.

        Raises
        ------
        ValueError
            If the file is not in the current catalog format. Regenerate it.
        """
        from astrogwb.utils.io import load

        tree, metadata, _ = load(path, metadata_type)
        data: dict[str, Any] = dict(tree)
        version = int(data.get("format_version", 1))
        if version != FORMAT_VERSION:
            raise ValueError(
                f"catalog format version {version} is not supported "
                f"(expected {FORMAT_VERSION}); regenerate the catalog"
            )
        catalog = cls(
            frequencies=data["frequencies"],
            intensity=data["intensity"],
            intrinsic=dict(data["intrinsic"]),
            proposal_log_prob=data.get("proposal_log_prob"),
            reference_redshift=float(data["reference_redshift"]),
            reference_distance=float(data["reference_distance"]),
        )
        return catalog, metadata
