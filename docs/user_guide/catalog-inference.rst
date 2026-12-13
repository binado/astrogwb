Predicting a background and evaluating a likelihood
===================================================

Set ``JAX_ENABLE_X64=1`` before starting Python to run the examples
in double precision. Run the code blocks in order in the same session.

A reference catalog places intrinsic sources drawn from a proposal population at one
reference redshift, face-on, and generates their intensities:

.. code:: python

   import jax
   import numpy as np

   from astrogwb.background import (
       CatalogBackground,
       ReferenceCatalog,
       ReweightedCatalogBackground,
   )
   from astrogwb.populations import coba
   from astrogwb.waveform import WaveformConfig, waveform_generator

   params = {
       "H0": 67.66,
       "Omega_m": 0.3096,
       "gamma": 2.35,
       "kappa": 4.4,
       "z_peak": 2.14,
       "R0": 240.0,
       "minimum_mass": 1.0,
       "mass_width": 1.5,
   }
   waveform = WaveformConfig(
       approximant="AnalyticInspiral",
       minimum_frequency=2.0,
       maximum_frequency=2048.0,
       reference_frequency=2.0,
       sampling_frequency=4096.0,
       frequency_resolution=1.0,
   )
   proposal = coba.bns(params, mass_model="uniform")
   catalog = ReferenceCatalog.from_population(
       proposal,
       waveform_generator(waveform),
       key=jax.random.key(42),
       num_samples=1024,
       sampling="sobol",
       reference_redshift=0.01,
       parameters=params,
   )

``from_population`` stores every source column of the proposal and its joint log
density, and binds the reference cosmology at construction. Pass
``store_log_prob=False`` for a catalog used only for direct expectations: no density is
evaluated, and reweighting such a catalog raises. Use
:meth:`~astrogwb.background.importance.ReferenceCatalog.from_samples` for draws made
elsewhere. Catalog files carry a format version, and files written by an older version
must be regenerated.

A spectrum prediction uses the reference catalog, with every source placed at a common
reference redshift and face-on, so that a source at any redshift is a rescaling of its
reference power. Intrinsic parameters are reweighted to a target population; redshift is
integrated by quadrature. The proposal and target log densities must use the same
variables and measure, so the target density is the same population evaluated at the
target parameters.

.. code:: python

   import numpy as np

   from astrogwb.cosmology import FlatLCDM
   from astrogwb.rates import EventRate, GaussLegendre, madau_dickinson


   rate = EventRate(merger_rate=madau_dickinson, cosmology=FlatLCDM)
   frequencies = np.arange(10.0, 200.0, 2.0)
   background = CatalogBackground(
       catalog,
       rate=rate,
       frequencies=frequencies,
       redshift=GaussLegendre(64, 0.01, 20.0),
   )
   prediction = background(
       {**params, "H0": 70.0, "xi_0": 1.2, "xi_n": 1.91}, second_moment=True
   )

The cosmology, propagation and merger-rate parameters vary at evaluation. The intrinsic
target is fixed: with no ``target``, the catalog's own proposal is the target, the
importance weights are one, and no density is evaluated. To reweight to a different
intrinsic population, bind it at construction with ``target=coba.bns({**params,
"mass_width": 1.2}, mass_model="uniform")``. The weights
:math:`\exp(\log p - \log q)` are ordinary importance weights, computed once, and the
relative effective sample size is reported in ``prediction.diagnostics``. The proposal
must cover the target wherever it contributes. This is documented, not checked.

To vary the intrinsic population during inference, use
``ReweightedCatalogBackground(catalog, rate=rate, frequencies=frequencies,
redshift=redshift, population=coba.bns)``. Its parameters are those of the rate
together with the population's hyperparameters: at every call it binds
``coba.bns(params)``, scores the catalog and forms the requested moments. It agrees
with ``CatalogBackground`` for a fixed target evaluated at the same parameters. Use
``functools.partial(coba.bns, mass_model="gaussian")`` to select a model family. The
mean costs one density pass over the catalog; the dense second moment costs
:math:`O(F_{\mathrm{ref}}^2 N)` at every point, so prefer ``CatalogBackground``
when the population is fixed. Gradients with respect to population parameters are
reliable for a smooth target inside its support, since a moving hard boundary changes
which sources contribute. The proposal must cover the whole target family.

``prediction.spectral_density`` is the background’s mean, :math:`S_h = 2\mathcal
R\langle I\rangle`, and ``prediction.intensity_second_moment`` is :math:`4\mathcal
R\langle I I'\rangle`, the raw second moment that sets the shot noise of a Poisson
catalog. A detector network’s cross powers are Gaussian with the dense covariance
``Sigma + intensity_second_moment * connected_overlap / T`` (elementwise), with
``Sigma`` the detector noise, ``connected_overlap`` the network’s sky and polarization
average and ``T`` the observation time in Julian years. An experiment resolves the
network from the detectors once and holds no observations; calling it returns a NumPyro
distribution over one packed cross-power vector. The data are keyed by the sorted
detector-name pair and ``pack`` stacks them into that layout:

.. code:: python

   from astrogwb.detector import load_detector
   from astrogwb.inference import DenseGaussianExperiment

   # Placeholder observations on the model frequency grid.
   c_12 = c_13 = c_23 = np.zeros_like(frequencies)

   experiment = DenseGaussianExperiment(
       background,
       {name: load_detector(name) for name in ("E1", "E2", "E3")},
       observation_time=1.0,
   )
   observed = experiment.pack({("E1", "E2"): c_12, ("E1", "E3"): c_13, ("E2", "E3"): c_23})
   log_likelihood = experiment(params).log_prob(observed)
   mocks = experiment(params).sample(jax.random.key(0), sample_shape=(32,))

``experiment.unpack`` restores the pair-keyed arrays, with ``NaN`` in masked bins.
``experiment(params)`` is exactly ``experiment.distribution(experiment.background(params))``:
inside a NumPyro model, call ``experiment.background(params)`` once to record
``prediction.total_merger_rate`` and ``prediction.diagnostics`` as deterministic sites,
then score ``experiment.distribution(prediction)``. ``experiment.masked_generalized_orfs``
holds the network's four weighted generalized ORFs and
``experiment.covariance_components(prediction)`` splits the covariance into its
detector-noise, count, intensity and polarization terms; the count term needs the
prediction's ``total_merger_rate``, scoring does not. Its no-shot-noise limit, the
diagonal detector noise alone, is ``DiagonalGaussianExperiment``, which takes the same
arguments without ``key``, ``num_draws`` and ``generalized_orfs``.

Fixed-population cosmology analysis
-----------------------------------

With the intrinsic population fixed, the catalog background is the right model: its
importance weights are computed once. ``grid_log_likelihood`` sweeps the experiment
over a grid of cosmological parameters under one compilation, with every other
parameter fixed. It takes the experiment, the packed observation and the grids, and
returns the log likelihood with the grid axes in the order of ``grids``; a leading batch
axis of ``observed`` follows them. ``grid_log_prior`` evaluates the prior on the same
grid.

.. code:: python

   import jax.numpy as jnp

   from astrogwb.inference import grid_log_likelihood

   grids = {"H0": jnp.linspace(60.0, 80.0, 5), "Omega_m": jnp.linspace(0.25, 0.35, 4)}
   fixed = {name: value for name, value in params.items() if name not in grids}
   fixed |= {"xi_0": 1.0, "xi_n": 1.91}
   cosmology_grid = grid_log_likelihood(experiment, observed, grids, fixed=fixed)
   assert cosmology_grid.shape == (5, 4)

Varying-population example
--------------------------

To infer the population hyperparameters, build the experiment on a
``ReweightedCatalogBackground``. The experiment is the same and so is the call: the
population's hyperparameters are simply more entries of ``params``.

.. code:: python

   varying = ReweightedCatalogBackground(
       catalog,
       rate=rate,
       frequencies=frequencies,
       redshift=GaussLegendre(64, 0.01, 20.0),
       population=lambda p: coba.bns(p, mass_model="uniform"),
   )
   varying_experiment = DenseGaussianExperiment(
       varying,
       {name: load_detector(name) for name in ("E1", "E2", "E3")},
       observation_time=1.0,
   )
   widths = {"mass_width": jnp.linspace(1.2, 1.8, 3)}
   fixed = {name: value for name, value in params.items() if name != "mass_width"}
   fixed |= {"xi_0": 1.0, "xi_n": 1.91}
   population_grid = grid_log_likelihood(
       varying_experiment, observed, widths, fixed=fixed
   )
   assert population_grid.shape == (3,)

Inside a NumPyro model, sample the parameters, call ``experiment.background`` once
and score ``experiment.distribution(prediction)`` against the packed observation.

Any pytree implementing ``BackgroundModel`` works in place of a catalog model, for
example a ``jax.tree_util.Partial`` of a module-level function returning a
``BackgroundPrediction``.
