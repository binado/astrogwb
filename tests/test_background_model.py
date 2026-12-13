"""The background prediction protocol and its static moment request."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import pytest
from jax.typing import ArrayLike
from tolerances import assert_close

from astrogwb.background import BackgroundPrediction
from astrogwb.background.model import _prepare_background

FREQUENCIES = jnp.linspace(10.0, 100.0, 5)


@dataclass(frozen=True)
class MeanOnly:
    """A user-defined model with neither a catalog nor a merger rate."""

    frequencies: jax.Array

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        return jnp.asarray(params["amplitude"] * self.frequencies)

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        return BackgroundPrediction(
            jnp.asarray(params["amplitude"] * self.frequencies), None, None, {}
        )


@dataclass(frozen=True)
class TwoMoment:
    """A model whose second moment is the outer product of its mean."""

    frequencies: jax.Array

    def spectral_density(self, params: Mapping[str, ArrayLike]) -> jax.Array:
        return jnp.asarray(params["amplitude"] * self.frequencies)

    def __call__(
        self, params: Mapping[str, ArrayLike], *, second_moment: bool = False
    ) -> BackgroundPrediction:
        density = jnp.asarray(params["amplitude"] * self.frequencies)
        moment = jnp.outer(density, density) if second_moment else None
        return BackgroundPrediction(
            density, moment, jnp.asarray(2.0), {"norm": jnp.sum(density)}
        )


for model in (MeanOnly, TwoMoment):
    jax.tree_util.register_dataclass(model, data_fields=["frequencies"], meta_fields=[])


def test_mean_only_model_prepares_without_a_second_moment() -> None:
    prepared = _prepare_background(MeanOnly(FREQUENCIES), second_moment=False)
    prediction = prepared({"amplitude": 3.0})

    assert_close(prediction.spectral_density, 3.0 * FREQUENCIES)
    assert prediction.intensity_second_moment is None
    assert prediction.total_merger_rate is None
    assert_close(prepared.frequencies, FREQUENCIES)


def test_second_moment_request_of_a_mean_only_model_fails_clearly() -> None:
    prepared = _prepare_background(MeanOnly(FREQUENCIES), second_moment=True)

    with pytest.raises(ValueError, match="second moment"):
        prepared({"amplitude": 3.0})


@pytest.mark.parametrize("second_moment", [False, True])
def test_two_moment_model_receives_the_static_request_under_jit(
    second_moment: bool,
) -> None:
    prepared = _prepare_background(TwoMoment(FREQUENCIES), second_moment=second_moment)
    prediction = jax.jit(lambda p, params: p(params))(prepared, {"amplitude": 2.0})

    assert (prediction.intensity_second_moment is not None) is second_moment
    if second_moment:
        assert_close(
            prediction.intensity_second_moment,
            jnp.outer(2.0 * FREQUENCIES, 2.0 * FREQUENCIES),
        )


def test_prediction_tree_is_stable_across_parameter_points() -> None:
    prepared = _prepare_background(TwoMoment(FREQUENCIES), second_moment=True)
    trees = [
        jax.tree_util.tree_structure(prepared({"amplitude": amplitude}))
        for amplitude in (1.0, 5.0)
    ]

    assert trees[0] == trees[1]


def test_changing_the_request_changes_the_prepared_structure() -> None:
    mean = _prepare_background(TwoMoment(FREQUENCIES), second_moment=False)
    both = _prepare_background(TwoMoment(FREQUENCIES), second_moment=True)

    assert jax.tree_util.tree_structure(mean) != jax.tree_util.tree_structure(both)


def test_background_layer_does_not_import_inference() -> None:
    import ast
    from pathlib import Path

    import astrogwb.background

    root = Path(astrogwb.background.__file__).parent
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            assert not any(name.startswith("astrogwb.inference") for name in names), (
                path
            )
