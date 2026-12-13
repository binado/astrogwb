"""The Gaussian experiment against ``pygwb.pe.PowerLawModel``.

Without shot noise the dense experiment is pygwb's diagonal one in other
units: every bin's residual over its standard deviation is the same number.
The two normalizations differ by the parameter-independent Jacobian of the
change of units, so log-likelihood differences between parameter points are
compared.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import PYGWB_POWER_FRACTION
from jax.typing import ArrayLike
from numpy.typing import NDArray
from tolerances import assert_close

from astrogwb.background import BackgroundPrediction
from astrogwb.background.spectral import spectral_density_from_omega_gw
from astrogwb.detector import Network, network_pairs
from astrogwb.inference import DiagonalGaussianExperiment


@dataclass(frozen=True)
class PowerLawSpectrum:
    """A power-law energy spectrum, a spectral-density model without shot noise."""

    frequencies: jax.Array
    reference_frequency: float
    hubble_constant: float

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        omega = jnp.asarray(params["omega_ref"]) * (
            self.frequencies / self.reference_frequency
        ) ** jnp.asarray(params["alpha"])
        return spectral_density_from_omega_gw(
            omega, self.frequencies, hubble_constant=self.hubble_constant
        )

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        if second_moment:
            raise ValueError("a power law has no shot noise")
        return BackgroundPrediction(self.spectral_density(params), None, None, {})


jax.tree_util.register_dataclass(
    PowerLawSpectrum,
    data_fields=["frequencies"],
    meta_fields=["reference_frequency", "hubble_constant"],
)


@pytest.fixture
def experiment(
    pygwb_reference: Mapping[str, NDArray[np.float64]],
    frequencies: NDArray[np.float64],
    hubble_constant: float,
    observation_years: float,
    exact_network: Network,
) -> DiagonalGaussianExperiment[PowerLawSpectrum]:
    model = PowerLawSpectrum(
        jnp.asarray(frequencies),
        float(pygwb_reference["reference_frequency"]),
        hubble_constant,
    )
    return DiagonalGaussianExperiment(
        model, exact_network, observation_time=observation_years
    )


def test_log_likelihood_differences_match_pygwb(
    pygwb_reference: Mapping[str, NDArray[np.float64]],
    experiment: DiagonalGaussianExperiment[PowerLawSpectrum],
    exact_network: Network,
) -> None:
    csd = pygwb_reference["csd"] / PYGWB_POWER_FRACTION
    observed = experiment.pack(
        dict(zip(network_pairs(exact_network), csd, strict=True))
    )
    values = jnp.stack(
        [
            experiment({"omega_ref": omega_ref, "alpha": alpha}).log_prob(observed)
            for omega_ref, alpha in pygwb_reference["likelihood_points"]
        ]
    )

    reference = pygwb_reference["likelihood_log_values"]
    # The reference is stored in single precision.
    assert_close(values - values[0], reference - reference[0], rtol=1e-6)
