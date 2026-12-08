"""The public namespaces export exactly the names they list."""

from __future__ import annotations

import importlib

import pytest

SUBPACKAGES = [
    "astrogwb.background",
    "astrogwb.detector",
    "astrogwb.distributions",
    "astrogwb.inference",
    "astrogwb.populations",
    "astrogwb.statistics",
    "astrogwb.waveform",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_every_exported_name_resolves(name: str) -> None:
    module = importlib.import_module(name)
    missing = [attr for attr in module.__all__ if not hasattr(module, attr)]
    assert not missing


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_exports_are_unique(name: str) -> None:
    module = importlib.import_module(name)
    assert len(module.__all__) == len(set(module.__all__))
