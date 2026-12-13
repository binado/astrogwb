Simulating detector-pair backgrounds
====================================

From a population and a rate
----------------------------

:func:`~astrogwb.background.simulation.simulate` composes an intrinsic
:class:`~astrogwb.populations.Population` with an
:class:`~astrogwb.rates.EventRate`. Pass the same ``redshift`` interval you give
the background prediction. Poisson counts use
``rate.total_rate(params, redshift=redshift) * segment_duration``, redshifts are
drawn from the normalized rate law, and distances follow from the rate's
cosmology and any ``xi_0``, ``xi_n`` in ``params``. Inclination, sky position,
polarization angle and coalescence phase are drawn isotropically. Exactly as
many sources as the counts need are generated, so there is no pool to size.

.. code:: python

   from astrogwb.background.simulation import simulate
   from astrogwb.cosmology import FlatLCDM
   from astrogwb.populations import coba
   from astrogwb.rates import EventRate, GaussLegendre, madau_dickinson

   rate = EventRate(merger_rate=madau_dickinson, cosmology=FlatLCDM)
   draw = simulate(
       key, population=coba.bns, rate=rate, params=params,
       redshift=GaussLegendre(64, 0.01, 20.0), generator=generator, network=hl,
       num_segments=1024, segment_duration=16.0,
   )

``population`` may be a factory, bound at ``params``, or an already bound
``Population``. For a fixed key, ``simulate_detector_noise`` does not change the
sources or counts.

Fixed event pools
-----------------

Supply a fixed pool of physical events as a mapping of column names to arrays. Each row
must describe one merger from the population whose **observer-frame rate**, in events
per second, is passed to the simulator. Apply any redshift or selection cuts to both the
pool and its rate. The pool size only controls how many distinct mergers are available.
The simulation functions require JAX x64 mode: call
:func:`~astrogwb.runtime.configure_runtime`, or set ``JAX_ENABLE_X64=1`` before starting
Python.

.. code:: python

   from astrogwb.background.simulation import simulate_background
   from astrogwb.detector import network_pairs, select_network
   from astrogwb.waveform import waveform_generator

   hl = select_network(None, ["H1", "L1"])
   generator = waveform_generator(waveform_config)
   draw = simulate_background(
       key, sources, generator, hl,
       poisson_rate=0.02, num_segments=1024, segment_duration=16.0,
   )
   pairs = network_pairs(hl)
   counts = draw.segment_counts
   pair_cross_power = draw.pair_spectral_density  # (detector pairs, frequencies)

The pool supplies the waveform inputs (including source-frame masses, redshift,
luminosity distance in Mpc, inclination and coalescence phase) and the projection angles
``right_ascension``, ``declination`` and ``polarization_angle`` in radians. Each segment
gets an independent Poisson count with mean ``poisson_rate * segment_duration``. The
simulator chooses rows uniformly without replacement across all segments and draws each
merger’s geocentric arrival time uniformly relative to its segment center. If the
realized total exceeds capacity, enlarge the pool and repeat with the same key.

Each detector receives both polarizations with its antenna response and geometric delay.
The code uses fixed sidereal geometry (GMST zero) and places the complete waveform in
the assigned segment. The output contains one row per detector pair in
``network_pairs(hl)`` order. ``waveform_batch_size`` limits waveforms per kernel call
and ``segment_batch_size`` limits the consecutive segments whose coherent strain
is held in memory at once; both default to 1024 and set cost, not the result.
Noise is added to a segment batch after its waveform calls finish. For a fixed
seed, each segment receives the same noise for any batch sizes.

Command line
------------

``astrogwb simulate`` runs the simulator on a population catalogue (HDF5 or
CSV, canonical gwmock-pop column names) and writes one HDF5 file. HDF5
catalogues are read from ``source_parameters`` by default, a compound dataset
or a group of one dataset per column. Use ``--population-root`` to select a
different dataset or group path, or pass ``root`` to
:func:`~astrogwb.populations.io.read_population_file` in Python:

::

   astrogwb simulate 41.h5 events.h5 \
       --waveform-config waveform.toml --network H1,L1 \
       --poisson-rate 0.00317 --num-segments 1024 --segment-duration 16 --seed 41

The output configuration records the population path and selected root.

The CLI passes ``jax.random.key(seed)`` directly to the simulator. Use a
different seed for each independent draw.

Use ``--network`` to list the detector names. By default, the CLI resolves them
from the bundled catalog. If you pass ``--detector-config detectors.toml`` with
``--network H1,L1``, the TOML file must define both ``[detectors.H1]`` and
``[detectors.L1]``. To select from that file in Python, use
``select_network(load_detectors_from_file(Path("detectors.toml")), ["H1", "L1"])``.
Use ``--waveform-batch-size`` and ``--segment-batch-size`` to set the waveform limit per
kernel call and the segment limit per memory batch.

The catalogue must hold ``distance`` (luminosity distance in Mpc, renamed
``luminosity_distance``), the sky columns, and the detector-frame or source-frame
masses; other columns pass through. ``--waveform-config`` is a TOML file of the
``WaveformConfig`` fields. ``--poisson-rate`` is the observer-frame rate of the population the catalogue
represents, in events per second.
Each segment includes source interference. Add ``--simulate-detector-noise``
to also simulate detector noise. The HDF5 file stores the ``BackgroundDraw``
as root datasets ``frequencies``, ``segment_counts`` and ``pair_spectral_density``.
Root attributes include the ``SimulationConfig`` as JSON in ``metadata``,
the astrogwb ``version``, and ``format_version = 2``, which the reader checks.
The h5t schema checks that each row of ``pair_spectral_density`` has one value
per entry in ``frequencies``.
``BackgroundDraw.write(path, config, **attrs)`` stores extra root attributes in the same
atomic write. ``BackgroundDraw.read_attrs`` reads them back. The on-disk config
stores the resolved detector definitions, so ``BackgroundDraw.read`` can
reconstruct the network directly. Use the stored network and frequency grid to evaluate
``effective_psd`` and ``pair_cross_power_std`` with the original observation duration.

Normalization and noise
-----------------------

Let :math:`K` be the sum of individual event cross-powers for a detector pair, :math:`C`
the sum of segment cross-powers of coherent strain plus detector noise, and :math:`T`
the number of segments times their duration :math:`\tau`. With noise enabled,
empty segments also receive noise. For a bin of width :math:`\Delta f` the returned
pair spectrum in inverse Hz is

.. math::


   Y = \frac{5}{T}\left[(1-r)K+rC\right], \qquad
   r=(\tau\Delta f)^{-1/2}.

Each bin must contain a positive whole number of segment Fourier modes. For an
isotropic unpolarized population, :math:`E[Y_{ab}]=\gamma_{ab} S_h`.
``astrogwb.statistics.cross_correlation_estimator`` combines a network’s rows using its
overlap functions and PSDs.

Use ``simulate_detector_noise=True`` to add detector noise from Python. Either
setting includes source interference. For the deterministic sum :math:`5K/T`
of individual powers from **all** supplied events, call
``project_background(sources, generator, hl, observation_seconds=T)``.

Repeated draws from one stored pool describe realizations conditional on that pool.
Generate independent pools to include population sampling scatter in ensemble
comparisons.
