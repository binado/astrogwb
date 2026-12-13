# astrogwb

Model the stochastic gravitational-wave background from compact-binary
populations and perform Bayesian inference with detector networks.

## Installation

Requires Python 3.12 or newer.

```bash
pip install astrogwb
```

Use `pip install "astrogwb[cli]"` for the simulation command,
or `pip install "astrogwb[io]"` for HDF5 serialization.
JAX CUDA extras are available as `astrogwb[cuda]` (CUDA 12) and `astrogwb[cuda13]` (CUDA 13). Choose one for your system.

## Usage

Predict the strain spectral density of a binary neutron star population,
simulate its cross power in the Hanford and Livingston detectors, and evaluate
the same observation with two likelihoods. Set `JAX_ENABLE_X64=1` before
starting Python and run the blocks in order in the same session.

Draw a population with a shared intrinsic model and redshift window for the
simulation and the prediction:

```python
import jax
import numpy as np

from astrogwb.background.importance import CatalogModel, ReferenceCatalog
from astrogwb.background.simulation import simulate_background
from astrogwb.constants import SECONDS_PER_YEAR
from astrogwb.detector import load_detector, network_pairs
from astrogwb.distributions.redshift import RedshiftDistribution
from astrogwb.inference import DenseGaussianExperiment, DiagonalGaussianExperiment
from astrogwb.populations import coba
from astrogwb.rates import madau_dickinson_rate
from astrogwb.utils.numpyro import sample_and_logprob
from astrogwb.waveform import WaveformConfig, waveform_generator

params = {
    "H0": 67.66, "Omega_m": 0.3096,
    "gamma": 2.35, "kappa": 4.4, "z_peak": 2.14, "local_merger_rate": 240.0,
    "minimum_mass": 1.0, "mass_width": 1.5,
}
z_min, z_max = 0.01, 2.0
mass_sites = ("source_frame_mass_1", "source_frame_mass_2")

def merger_rate(z, p):
    return madau_dickinson_rate(
        z, p["gamma"], p["kappa"], p["z_peak"], p["local_merger_rate"]
    )

intrinsic_key, redshift_key, draw_key, overlap_key = jax.random.split(
    jax.random.key(42), 4
)
samples, proposal_log_prob = sample_and_logprob(
    coba.source_model(params, mass_model="uniform"),
    intrinsic_key,
    num_samples=1024,
    density_sites=mass_sites,
)
redshifts = RedshiftDistribution(
    params=params,
    source_frame_distribution=merger_rate,
    minimum_redshift=z_min,
    maximum_redshift=z_max,
)
shape = (len(samples[mass_sites[0]]),)
z = redshifts.sample(redshift_key, shape)
rng = np.random.default_rng(42)
sources = {
    **samples,
    "redshift": z,
    "luminosity_distance": redshifts.luminosity_distance(z),
    "right_ascension": rng.uniform(0, 2 * np.pi, shape),
    "declination": np.arcsin(rng.uniform(-1, 1, shape)),
    "polarization_angle": rng.uniform(0, np.pi, shape),
}
```

Simulate the Hanford-Livingston cross powers and predict the strain spectral
density `S_h(f)` with a reference catalog. The simulation returns one row of
cross powers per detector pair, ordered by `network_pairs(network)`; the mean
pair cross power is the overlap reduction function times `S_h(f)`.

```python
network = {name: load_detector(name) for name in ("H1", "L1")}
waveform = WaveformConfig(
    approximant="AnalyticInspiral",
    minimum_frequency=20.0,
    maximum_frequency=32.0,
    reference_frequency=20.0,
    sampling_frequency=256.0,
    frequency_resolution=1.0,
)
num_segments, segment_duration = 8, 1024.0
draw = simulate_background(
    draw_key, sources, waveform_generator(waveform), network,
    poisson_rate=float(redshifts.total_merger_rate()),
    num_segments=num_segments,
    segment_duration=segment_duration,
    simulate_detector_noise=True,
)
observed = dict(zip(network_pairs(network), draw.pair_spectral_density, strict=True))

# Redshift rescaling can query the reference waveforms above the observed band.
reference_waveform = waveform.model_copy(update={"maximum_frequency": 100.0})
catalog = ReferenceCatalog.from_samples(
    waveform_generator(reference_waveform),
    samples,
    intrinsic_sites=mass_sites,
    proposal_log_prob=proposal_log_prob,
    reference_redshift=z_min,
    parameters=params,
)
model = CatalogModel.from_catalog(
    catalog,
    merger_rate=merger_rate,
    frequencies=draw.frequencies,
    minimum_redshift=z_min,
    maximum_redshift=z_max,
    num_redshift_nodes=32,
    target_matches_proposal=True,
)
strain_spectral_density = model.spectral_density(params)  # One value per frequency.
```

Score the observation with `DiagonalGaussianExperiment` for detector noise
alone and `DenseGaussianExperiment` to include shot noise. Both take the
observation time in Julian years. Calling an experiment at `params` returns a
NumPyro distribution over one packed cross-power vector, and `pack` stacks the
pair-keyed data into that layout.

```python
observation_time = num_segments * segment_duration / SECONDS_PER_YEAR
detector_noise = DiagonalGaussianExperiment(
    model, network, observation_time=observation_time
)
with_shot_noise = DenseGaussianExperiment(
    model, network, observation_time=observation_time,
    key=overlap_key, num_draws=256,
)
data = detector_noise.pack(observed)
print("Detector noise:", detector_noise(params).log_prob(data))
print("With shot noise:", with_shot_noise(params).log_prob(data))
```

See the [documentation](https://astrogwb.readthedocs.io/en/latest/) for the
full [quickstart](https://astrogwb.readthedocs.io/en/latest/getting_started/quickstart.html),
the catalog-inference and simulator-pipeline guides, and the API reference.

## Features

- Analytic inspiral spectra and importance-weighted population predictions.
- Detector responses, sensitivity curves, and network signal-to-noise ratios.
- Segmented background simulations and a likelihood that includes shot noise.

## License

[MIT](LICENSE)
