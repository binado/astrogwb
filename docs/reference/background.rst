Background spectra and sensitivity
==================================

.. currentmodule:: astrogwb

Prediction protocol
-------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~background.BackgroundModel
   ~background.BackgroundPrediction

Analytic spectra
----------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~background.inspiral_spectral_density
   ~background.analytic.PopulationFunction
   ~background.analytic.JointMassFunction

Spectral conversions
--------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~background.spectral.omega_gw_from_spectral_density
   ~background.spectral.spectral_density_from_omega_gw
   ~background.spectral.characteristic_strain
   ~background.spectral.characteristic_noise

Signal-to-noise ratio
---------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~background.snr.spectral_snr_squared_per_bin
   ~background.snr.spectral_snr_squared
   ~background.snr.spectral_snr_squared_per_log_frequency
   ~background.snr.spectral_snr
