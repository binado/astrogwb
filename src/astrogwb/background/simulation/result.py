"""The result of a background simulation and its HDF5 file format."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import h5t
import numpy as np
from jaxtyping import Shaped
from numpy.typing import NDArray
from pydantic import field_validator

from astrogwb import __version__
from astrogwb.background.simulation.config import SimulationConfig
from astrogwb.utils.io import atomic_path, h5py

__all__ = ["BackgroundDraw"]

#: The layout version of the files :meth:`BackgroundDraw.write` writes.
_FORMAT_VERSION = 2

#: Root attributes :meth:`BackgroundDraw.write` owns.
_RESERVED_ATTRS = frozenset({"metadata", "version", "format_version"})


class _BackgroundFile(h5t.Group):
    frequencies: Shaped[np.ndarray, "frequencies"]  # noqa: F821, UP037
    pair_spectral_density: Shaped[np.ndarray, "pairs frequencies"]
    segment_counts: Shaped[np.ndarray, "segments"]  # noqa: F821, UP037

    @field_validator("attrs")
    @classmethod
    def _validate_format(cls, attrs: Mapping[str, Any]) -> Mapping[str, Any]:
        _check_format(attrs)
        return attrs


class BackgroundDraw(NamedTuple):
    """One realized background projected onto a detector network.

    Attributes
    ----------
    frequencies
        The frequency grid in Hz, ``(F,)``.
    pair_spectral_density
        Pair cross powers :math:`Y_{ab}` in :math:`\\mathrm{Hz}^{-1}`, shaped
        ``(pairs, frequencies)`` in :func:`~astrogwb.detector.network_pairs` order.
        For an isotropic background, the mean is :math:`\\gamma_{ab} S_h`,
        with :math:`\\gamma_{ab}` the normalized overlap reduction function.
    segment_counts
        The number of events in each segment, ``(num_segments,)``. The
        projection of :func:`project_background` has one entry for the whole
        observation.
    """

    frequencies: NDArray[np.float64]
    pair_spectral_density: NDArray[np.float64]
    segment_counts: NDArray[np.int64]

    def write(
        self,
        path: str | Path,
        config: SimulationConfig,
        /,
        **attrs: str | float,
    ) -> Path:
        """Write the background and the configuration it was simulated with, atomically.

        The file holds the datasets ``frequencies``, ``segment_counts`` and
        ``pair_spectral_density``. Its root attributes
        are ``metadata``, the configuration as JSON, ``format_version``, the
        integer layout version :meth:`read` keys on, and ``version``, the
        astrogwb version that wrote it (informational), plus any ``attrs``.

        Parameters
        ----------
        path
            File path.
        config
            The configuration the background was simulated with.
        **attrs
            Extra root attributes, written in the same atomic write and read
            back by :meth:`read_attrs`.

        Returns
        -------
        pathlib.Path
            The file written.

        Raises
        ------
        ValueError
            If the arrays have incompatible shapes, or if ``attrs`` contains a
            value HDF5 cannot store or uses a reserved key (``metadata``,
            ``version`` or ``format_version``).
        """
        clashes = sorted(_RESERVED_ATTRS.intersection(attrs))
        if clashes:
            raise ValueError(f"attrs may not use the reserved keys {clashes}")
        file = _BackgroundFile(
            attrs={
                "metadata": json.dumps(config.to_metadata()),
                "version": __version__,
                "format_version": _FORMAT_VERSION,
                **attrs,
            },
            frequencies=np.asarray(self.frequencies),
            pair_spectral_density=np.asarray(self.pair_spectral_density),
            segment_counts=np.asarray(self.segment_counts),
        )
        with atomic_path(path) as staging:
            try:
                file.model_dump_hdf5(staging, mode="w")
            except h5t.ValidationError as error:
                raise ValueError(f"{path}: {error}") from error
        return Path(path)

    @classmethod
    def read(cls, path: str | Path) -> tuple[BackgroundDraw, SimulationConfig]:
        """Read a background and its configuration written by :meth:`write`.

        Parameters
        ----------
        path
            File path.

        Returns
        -------
        BackgroundDraw
            The background's pair spectra in canonical order.
        SimulationConfig
            The configuration it was simulated with.

        Raises
        ------
        ValueError
            If the file has an invalid layout or an unsupported format version.
        """
        try:
            file = _BackgroundFile.model_validate_hdf5(path)
        except h5t.ValidationError as error:
            raise ValueError(f"{path}: {error}") from error
        config = SimulationConfig.from_metadata(json.loads(file.attrs["metadata"]))
        draw = cls(
            np.asarray(file.frequencies, dtype=np.float64),
            np.asarray(file.pair_spectral_density, dtype=np.float64),
            np.asarray(file.segment_counts, dtype=np.int64),
        )
        return draw, config

    @staticmethod
    def read_attrs(path: str | Path) -> dict[str, str | float | int]:
        """The extra root attributes :meth:`write` stored as ``attrs``.

        Parameters
        ----------
        path
            File path.

        Returns
        -------
        dict
            The attributes other than the reserved ``metadata``, ``version``
            and ``format_version``, as Python scalars.

        Raises
        ------
        ValueError
            As for :meth:`read`, if the file's format is not readable.
        """
        with h5py.File(path, "r") as file:
            try:
                _check_format(file.attrs)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            return {
                name: value.item() if isinstance(value, np.generic) else value
                for name, value in file.attrs.items()
                if name not in _RESERVED_ATTRS
            }


def _check_format(attrs: Mapping[str, object]) -> None:
    """Raise unless the file's layout is one this version can read."""
    version = attrs.get("version")
    format_version = attrs.get("format_version")
    if format_version == _FORMAT_VERSION:
        return
    raise ValueError(
        f"format_version {format_version} (written by astrogwb "
        f"{version}); astrogwb {__version__} reads format version {_FORMAT_VERSION}; "
        "regenerate the background"
    )
