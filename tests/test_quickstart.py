"""The quickstart runs as written."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

QUICKSTART = Path(__file__).parents[1] / "docs" / "getting_started" / "quickstart.rst"
CODE_BLOCK = re.compile(
    r"^\.\. code-block:: python\n\n((?:(?:[ ]{3}.*)?\n)+)", re.MULTILINE
)


def _blocks() -> list[str]:
    return [
        textwrap.dedent(block) for block in CODE_BLOCK.findall(QUICKSTART.read_text())
    ]


@pytest.mark.integration
def test_the_code_blocks_run_in_order_in_one_session() -> None:
    blocks = _blocks()
    assert blocks
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(compile(block, str(QUICKSTART), "exec"), namespace)  # noqa: S102
    draw = namespace["draw"]
    assert np.all(np.isfinite(draw.pair_spectral_density))
