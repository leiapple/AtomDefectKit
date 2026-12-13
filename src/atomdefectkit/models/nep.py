"""NEP potentials from GPUMD, such as the NEP89 foundation model (``calorine`` backend).

The calculator is calorine's ``CPUNEP``, which runs on the CPU only. NEP89 is
not bundled with AtomDefectKit: it is downloaded once from the GPUMD repository
into a local cache and checked against a SHA-256 checksum. On machines without
internet access, download the file elsewhere and pass ``model_path``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from atomdefectkit.registry import register_model

logger = logging.getLogger(__name__)

#: Pretrained NEP models that can be downloaded by name.
#:
#: NEP89 is pinned to GPUMD tag v5.9.1. The file on the GPUMD master branch has
#: moved to the "format_version 1" layout, which calorine 4.1 cannot read yet;
#: the file at this tag has the same parameters in the legacy ``nep4_zbl`` layout
#: (identical since GPUMD v4.0).
PRETRAINED_NEP_MODELS = {
    "nep89": {
        "filename": "nep89_20250409.txt",
        "url": (
            "https://raw.githubusercontent.com/brucefan1983/GPUMD/v5.9.1/"
            "potentials/nep/nep89_20250409/nep89_20250409.txt"
        ),
        "sha256": "75168ece02e840e4a32644f982b78d43cba697f5b64b4c8134ab66c7a8c28be1",
    },
}


def nep_cache_dir() -> Path:
    """Return the folder that holds downloaded NEP model files.

    ``$ATOMDEFECTKIT_CACHE/nep`` if that variable is set, otherwise
    ``$XDG_CACHE_HOME/atomdefectkit/nep`` or ``~/.cache/atomdefectkit/nep``.
    """
    root = os.environ.get("ATOMDEFECTKIT_CACHE")
    if root:
        return Path(root).expanduser() / "nep"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "atomdefectkit" / "nep"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pretrained_nep_path(model_name: str = "nep89", cache_dir: str | os.PathLike | None = None) -> Path:
    """Return the local path of a pretrained NEP model, downloading it if needed.

    Args:
        model_name: Key of :data:`PRETRAINED_NEP_MODELS`, e.g. ``"nep89"``.
        cache_dir: Folder for downloaded files. Defaults to :func:`nep_cache_dir`.

    Returns:
        Path to the verified model file.

    Raises:
        ValueError: If the model name is unknown or the download fails its checksum.
    """
    key = model_name.lower()
    if key not in PRETRAINED_NEP_MODELS:
        raise ValueError(f"Unknown NEP model '{model_name}'. Choices: {', '.join(PRETRAINED_NEP_MODELS)}.")
    spec = PRETRAINED_NEP_MODELS[key]
    folder = Path(cache_dir).expanduser() if cache_dir else nep_cache_dir()
    target = folder / spec["filename"]

    if target.is_file():
        if _sha256(target) == spec["sha256"]:
            return target
        logger.warning("Checksum mismatch for cached %s; downloading it again.", target)

    folder.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s to %s", spec["url"], target)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(spec["url"], timeout=120) as response:
            shutil.copyfileobj(response, tmp)
    if _sha256(tmp_path) != spec["sha256"]:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded {spec['url']} does not match its SHA-256 checksum.")
    tmp_path.chmod(0o644)
    tmp_path.replace(target)
    return target


@register_model(
    "nep",
    metadata={
        "model_name": {
            "type": "str",
            "choices": sorted(PRETRAINED_NEP_MODELS),
            "description": "Pretrained NEP model downloaded from the GPUMD repository on first use and cached (see ATOMDEFECTKIT_CACHE). NEP89 covers 89 elements (Liang et al., Nat. Comput. Sci. 2026, doi:10.1038/s43588-026-01009-6).",
            "default": "nep89",
        },
        "model_path": {
            "type": "str",
            "description": "Path to a local NEP model file (nep.txt in the legacy GPUMD layout read by calorine). Optional, overrides model_name; use it on machines without internet access.",
        },
    },
)
def _build(params, device=None):
    """Import and build a calorine CPUNEP calculator.

    NEP inference through calorine runs on the CPU, so ``device`` is ignored.
    """
    from calorine.calculators import CPUNEP

    model_path = params.get("model_path")
    if model_path is None:
        model_path = pretrained_nep_path(params.get("model_name", "nep89"))
    elif not Path(model_path).expanduser().is_file():
        raise ValueError(f"NEP model file not found: {model_path}")

    if device and not str(device).lower().startswith("cpu"):
        logger.info("The NEP backend runs on the CPU; ignoring device=%r.", device)
    return CPUNEP(str(Path(model_path).expanduser()))
