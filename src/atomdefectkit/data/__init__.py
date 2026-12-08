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
import re
import warnings
from functools import lru_cache
from importlib import resources
from pathlib import Path

#: Reference-data kinds used by the workflows.
REFERENCE_KINDS = ("basic_properties", "stacking_fault", "traction_separation", "peierls_barrier")

MANIFEST_NAME = "manifest.json"


def miller_label(miller) -> str:
    """Return the filename label for a Miller index, e.g. ``(1, -1, 0) -> "110"``."""
    return "".join(str(abs(int(index))) for index in miller)


def _data_root():
    return resources.files(__name__)


def available_reference_materials() -> list[str]:
    """Return the material ids that ship packaged reference data."""
    return sorted(
        entry.name
        for entry in _data_root().iterdir()
        if entry.is_dir() and entry.joinpath(MANIFEST_NAME).is_file()
    )


@lru_cache(maxsize=None)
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
        label = miller_label(label)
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


#: Pre-0.2 file names inside the old per-kind folders, mapped to the new layout.
_LEGACY_PATTERNS = {
    "basic_properties": re.compile(r"^dft_(?P<material>\w+)\.json$"),
    "stacking_fault": re.compile(r"^(?P<material>[A-Za-z]+)_(?P<label>\d+)\.csv$"),
    "traction_separation": re.compile(r"^ts_(?P<material>[A-Za-z]+)_(?P<label>\d+)\.csv$"),
    "peierls_barrier": re.compile(r"^(?P<material>[A-Za-z]+)_bcc_VASP\.csv$"),
}


def reference_path(kind: str, filename: str) -> Path | None:
    """Look up a reference file by its pre-0.2 file name.

    .. deprecated::
        Use :func:`reference_file` with a material id and label instead.

    Args:
        kind: Reference-data kind, one of :data:`REFERENCE_KINDS`.
        filename: Old-style file name, e.g. ``"V_110.csv"`` or ``"dft_V.json"``.

    Returns:
        Path | None: Path to the packaged file, or ``None`` if it is missing.

    Raises:
        KeyError: If ``kind`` is not a known reference-data kind.
    """
    warnings.warn(
        "reference_path(kind, filename) is deprecated; use reference_file(material, kind, label).",
        DeprecationWarning,
        stacklevel=2,
    )
    if kind not in _LEGACY_PATTERNS:
        raise KeyError(f"Unknown reference-data kind {kind!r}. Choose from {REFERENCE_KINDS}.")
    match = _LEGACY_PATTERNS[kind].match(filename)
    if match is None:
        return None
    return reference_file(match["material"], kind, match.groupdict().get("label"))
