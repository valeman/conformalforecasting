"""Run every Python example in docs/methods, so documentation pages cannot go stale."""

from __future__ import annotations

import pathlib
import re
import warnings

import pytest

PAGES = sorted((pathlib.Path(__file__).parent.parent / "docs" / "methods").glob("*.md"))
MODULES = {"sklearn": "sklearn", "numba": "numba", "pandas": "pandas", "scipy": "scipy"}


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_docs_method_examples_run(page: pathlib.Path) -> None:
    text = page.read_text(encoding="utf-8")
    needs = re.search(r"<!-- requires:(.*?)-->", text)
    for name in (needs.group(1).split() if needs else []):
        pytest.importorskip(MODULES[name])
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, f"Every method page must include a runnable Python example: {page}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile("\n".join(blocks), str(page), "exec"), {"__name__": "__docs__"})
