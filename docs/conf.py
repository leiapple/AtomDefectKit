from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

project = "AtomDefectKit"
author = "Lei Zhang"
copyright = "2026, Lei Zhang"

try:
    release = version("atomdefectkit")
except PackageNotFoundError:
    release = "0.1.0"

version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "_generated", "Thumbs.db", ".DS_Store"]

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = f"{project} {release}"


def _write_model_parameters(app):
    """Write the model-parameter tables from the loaders' own metadata."""
    from pathlib import Path

    import atomdefectkit

    lines = []
    for name, params in sorted(atomdefectkit.available_model_metadata().items()):
        lines += [f"``{name}``", "^" * (len(name) + 4), ""]
        if not params:
            lines += ["No parameters.", ""]
            continue
        lines += [".. list-table::", "   :header-rows: 1", "   :widths: 20 15 65", ""]
        lines += ["   * - Parameter", "     - Default", "     - Description"]
        for key, spec in params.items():
            default = "required" if spec.get("required") else f"``{spec.get('default')!r}``"
            description = " ".join(str(spec.get("description", "")).split())
            choices = [str(c) for c in spec.get("choices", []) if c != "..."]
            if choices:
                description += " Choices: " + ", ".join(f"``{c}``" for c in choices) + "."
            lines += [f"   * - ``{key}``", f"     - {default}", f"     - {description}"]
        lines.append("")
    out = Path(app.srcdir) / "_generated" / "model_parameters.rst"
    out.parent.mkdir(exist_ok=True)
    text = "\n".join(lines) + "\n"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)


def setup(app):
    """Register the build-time generators."""
    app.connect("builder-inited", _write_model_parameters)
