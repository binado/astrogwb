"""Intrinsic source populations declared as NumPyro models.

:func:`population` decorates a NumPyro generative function; calling the
decorated function binds parameters to a :class:`Population`, which draws
sources (:meth:`~Population.sample`, :meth:`~Population.sample_qmc`) and scores
them (:meth:`~Population.log_prob`), the density importance weights divide by.
:mod:`astrogwb.populations.coba` is the BNS model. Callers supply the redshift
distribution and merger rate (:mod:`astrogwb.rates`).
"""

from astrogwb.populations import coba
from astrogwb.populations._types import Parameters
from astrogwb.populations.model import Population, population

__all__ = ["Parameters", "Population", "coba", "population"]
