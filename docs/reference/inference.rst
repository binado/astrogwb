Inference
=========

.. currentmodule:: astrogwb

Use :class:`~astrogwb.inference.DiagonalGaussianExperiment` for detector noise
alone and :class:`~astrogwb.inference.DenseGaussianExperiment` to include
background shot noise. Both take the observation time in Julian years, hold no
observations, and return a NumPyro distribution when called at parameters.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~inference.DenseGaussianExperiment
   ~inference.DiagonalGaussianExperiment
   ~inference.grid_log_likelihood
   ~inference.grid_log_prior
