"""The quickstart runs as written."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

DOCS = Path(__file__).parents[1] / "docs"
QUICKSTART = DOCS / "getting_started" / "quickstart.rst"
CATALOG_INFERENCE = DOCS / "user_guide" / "catalog-inference.rst"
CODE_BLOCK = re.compile(
    r"^\.\. code(?:-block)?:: python\n\n((?:(?:[ ]{3}.*)?\n)+)", re.MULTILINE
)


def _blocks(page: Path) -> list[str]:
    return [textwrap.dedent(block) for block in CODE_BLOCK.findall(page.read_text())]


@pytest.mark.integration
def test_the_code_blocks_run_in_order_in_one_session() -> None:
    blocks = _blocks(QUICKSTART)
    assert blocks
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(compile(block, str(QUICKSTART), "exec"), namespace)  # noqa: S102
    draw = namespace["draw"]
    assert np.all(np.isfinite(draw.pair_spectral_density))


@pytest.mark.integration
def test_the_catalog_inference_blocks_run_in_order_in_one_session() -> None:
    blocks = _blocks(CATALOG_INFERENCE)
    assert blocks
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(compile(block, str(CATALOG_INFERENCE), "exec"), namespace)  # noqa: S102
    assert np.all(np.isfinite(namespace["cosmology_grid"]))
    assert np.all(np.isfinite(namespace["population_grid"]))
