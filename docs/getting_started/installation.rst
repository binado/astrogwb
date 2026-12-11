Installation
============

``astrogwb`` requires Python 3.12 or newer.

.. code-block:: bash

   pip install astrogwb

Use ``pip install "astrogwb[cli]"`` for the simulation command,
or ``pip install "astrogwb[io]"`` for HDF5 catalog serialization.
JAX CUDA extras are available as ``astrogwb[cuda]`` (CUDA 12) and
``astrogwb[cuda13]`` (CUDA 13). Choose one for your system.

From a source checkout, build the documentation with ``just docs build``.
The build writes HTML to ``docs/_build/html``.
