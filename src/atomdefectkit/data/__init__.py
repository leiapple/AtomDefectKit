"""Packaged reference data for AtomDefectKit.

Reference data live in one folder per material::

    data/
      W/
        manifest.json
        basic_properties.json
        stacking_fault_110.csv
        ...

``manifest.json`` maps each data *key* (``"<kind>"`` or ``"<kind>_<label>"``,
for example ``"stacking_fault_110"``) to its file and describes the columns
and units. Use :func:`reference_file` to look a file up and
:func:`reference_manifest` to read its metadata. Adding reference data for a
new material only needs a new folder with a manifest; no code changes.
"""

from __future__ import annotations

import json
import warnings
from functools import cache
from importlib import resources
from pathlib import Path

#: Reference-data kinds used by the workflows.
REFERENCE_KINDS = (
    "basic_properties",
    "stacking_fault",
    "traction_separation",
    "peierls_barrier",
    "interaction",
)

#: CSV columns of each tabular kind. The result classes in :mod:`atomdefectkit.results`
#: write the same columns (``CSV_COLUMNS``), so model output and reference data
#: can be read with one reader.
REFERENCE_COLUMNS = {
    "stacking_fault": ("reaction_coordinate", "energy_J_per_m2"),
    "traction_separation": ("separation", "traction"),
    "peierls_barrier": ("reaction_coordinate", "energy_meV_per_dislocation"),
}

MANIFEST_NAME = "manifest.json"


def miller_file_label(miller) -> str:
    """Return the file-name label for a Miller index, e.g. ``(1, -1, 0) -> "110"``.

    Signs are dropped; for JSON keys use :func:`atomdefectkit.results.miller_json_key`.
    """
    return "".join(str(abs(int(index))) for index in miller)


def miller_label(miller) -> str:
    """Deprecated alias of :func:`miller_file_label`."""
    warnings.warn("miller_label is deprecated; use miller_file_label", DeprecationWarning, stacklevel=2)
    return miller_file_label(miller)


def _data_root():
    return resources.files(__name__)


def available_reference_materials() -> list[str]:
    """Return the material ids that ship packaged reference data."""
    return sorted(
        entry.name
        for entry in _data_root().iterdir()
        if entry.is_dir() and entry.joinpath(MANIFEST_NAME).is_file()
    )


@cache
def reference_manifest(material: str) -> dict | None:
    """Return the parsed manifest for ``material``, or ``None`` if it has no reference data."""
    manifest = _data_root().joinpath(material, MANIFEST_NAME)
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding="utf-8"))


def reference_key(kind: str, label=None) -> str:
    """Return the manifest key for a data kind and optional label.

    Args:
        kind: One of :data:`REFERENCE_KINDS`.
        label: Optional label, either a string such as ``"110"`` or a Miller
            index such as ``(1, -1, 0)``.
    """
    if kind not in REFERENCE_KINDS:
        raise KeyError(f"Unknown reference-data kind {kind!r}. Choose from {REFERENCE_KINDS}.")
    if label is None:
        return kind
    if not isinstance(label, str):
        label = miller_file_label(label)
    return f"{kind}_{label}"


def reference_file(material: str | None, kind: str, label=None) -> Path | None:
    """Return the packaged reference file for a material, or ``None`` if there is none.

    Args:
        material: Material id, e.g. ``"W"``. ``None`` returns ``None``.
        kind: One of :data:`REFERENCE_KINDS`.
        label: Optional label or Miller index, e.g. ``"110"`` or ``(1, -1, 0)``.

    Returns:
        Path | None: Path to the packaged file when the manifest lists it and it exists.

    Raises:
        KeyError: If ``kind`` is not a known reference-data kind.
    """
    key = reference_key(kind, label)
    if material is None:
        return None
    manifest = reference_manifest(material)
    if manifest is None:
        return None
    entry = manifest.get("files", {}).get(key)
    if entry is None:
        return None
    packaged = _data_root().joinpath(material, entry["file"])
    if packaged.is_file():
        return Path(str(packaged))
    return None
