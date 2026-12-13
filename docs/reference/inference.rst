Inference
=========

.. currentmodule:: astrogwb

Use :class:`~astrogwb.inference.DiagonalGaussianLikelihood` for detector noise
alone and :class:`~astrogwb.inference.DenseGaussianLikelihood` to include
background shot noise. Both take the observation time in years.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~inference.DenseGaussianLikelihood
   ~inference.DiagonalGaussianLikelihood
   ~inference.grid_log_likelihood
   ~inference.grid_log_prior
