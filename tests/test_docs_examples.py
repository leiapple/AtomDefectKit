"""The README and documentation examples import names that exist."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.rst")), *sorted((ROOT / "docs").glob("*.md"))]


def _python_blocks(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        yield from re.findall(r"```python\n(.*?)```", text, flags=re.S)
        return
    for match in re.finditer(r"\.\. code-block:: python\n\n((?:(?:   .*)?\n)+)", text):
        lines = match.group(1).splitlines()
        yield "\n".join(line[3:] for line in lines)


def _atomdefectkit_imports(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("atomdefectkit"):
            yield node.module, [alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("atomdefectkit"):
                    yield alias.name, []


CASES = sorted(
    {
        (path.relative_to(ROOT).as_posix(), module, tuple(names))
        for path in DOCS
        for block in _python_blocks(path)
        for module, names in _atomdefectkit_imports(block)
    }
)


def test_docs_have_examples():
    assert len(CASES) > 10


@pytest.mark.parametrize("doc, module, names", CASES)
def test_documented_imports_exist(doc, module, names):
    imported = __import__(module, fromlist=["_"])
    for name in names:
        if not hasattr(imported, name):
            __import__(f"{module}.{name}")  # a submodule
