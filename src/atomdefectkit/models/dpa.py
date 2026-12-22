"""DPA (Deep Potential) foundation models through DeePMD-kit's PyTorch backend.

The default is DPA4-Neo trained on OMat24. Pretrained models are downloaded by
DeePMD-kit, which checks their SHA-256 checksums, into the AtomDefectKit cache.
On machines without internet access, download the file elsewhere and pass
``model_path``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import numpy as np
from ase.calculators.calculator import all_changes

from atomdefectkit.registry import register_model
from atomdefectkit.utils.paths import model_cache_dir

logger = logging.getLogger(__name__)

#: Pretrained models for inorganic materials, by their DeePMD-kit name, with the
#: default head. DPA4 models have one head; the DPA-3 models are multi-task.
PRETRAINED_DPA_MODELS = {
    "DPA4-Nano-OMat24-v20260805": None,
    "DPA4-Mini-OMat24-v20260805": None,
    "DPA4-Neo-OMat24-v20260805": None,
    "DPA4-Air-OMat24-v20260805": None,
    "DPA4-Plus-OMat24-v20260805": None,
    "DPA-4.1C-Air-OAM": None,
    "DPA-3.1-3M": "Omat24",
    "DPA-3.2-5M": "Omat24",
    "DPA-3.3-1M": "Omat24",
}
DEFAULT_DPA_MODEL = "DPA4-Neo-OMat24-v20260805"

#: Download sources of the models that are missing from DeePMD-kit's own list.
#: The URL is the checkpoint of the Matbench Discovery entry.
EXTRA_DPA_SOURCES = {
    "DPA-4.1C-Air-OAM": {
        "urls": ["https://ndownloader.figshare.com/files/70537626"],
        "filename": "dpa-4.1c-air-oam-inference.pt",
        "sha256": "f888f0fc95fa2c0e9cdf6c1c5e6d1ad63d7dcb044929fb0f88729a32924ba77a",
    },
}


def resolve_dpa_model_name(model_name: str) -> str:
    """Return the DeePMD-kit spelling of a pretrained model name (case-insensitive)."""
    for name in PRETRAINED_DPA_MODELS:
        if name.lower() == model_name.lower():
            return name
    raise ValueError(f"Unknown DPA model '{model_name}'. Choices: {', '.join(PRETRAINED_DPA_MODELS)}.")


def pretrained_dpa_path(model_name: str = DEFAULT_DPA_MODEL, cache_dir: str | os.PathLike | None = None) -> Path:
    """Return the local path of a pretrained DPA model, downloading it if needed.

    Args:
        model_name: Key of :data:`PRETRAINED_DPA_MODELS`.
        cache_dir: Folder for downloaded files. Defaults to
            ``$ATOMDEFECTKIT_CACHE/dpa`` or ``~/.cache/atomdefectkit/dpa``.

    Returns:
        Path to the verified model file.
    """
    name = resolve_dpa_model_name(model_name)
    from deepmd.pretrained.download import resolve_model_path
    from deepmd.pretrained.registry import MODEL_REGISTRY as DEEPMD_MODELS

    if name in EXTRA_DPA_SOURCES:
        DEEPMD_MODELS.setdefault(name, EXTRA_DPA_SOURCES[name])
    folder = Path(cache_dir).expanduser() if cache_dir else model_cache_dir("dpa")
    return resolve_model_path(name, cache_dir=folder)


@contextmanager
def _deepmd_device(device: str | None) -> Iterator[None]:
    """Set the variables from which DeePMD-kit picks its device, then restore them.

    DeePMD-kit has no device argument. It reads ``DEVICE`` and ``LOCAL_RANK``
    once, when its PyTorch backend is first imported.
    """
    kind, _, index = str(device or "cuda").lower().partition(":")
    saved = {key: os.environ.get(key) for key in ("DEVICE", "LOCAL_RANK")}
    os.environ["DEVICE"] = kind
    if index:
        os.environ["LOCAL_RANK"] = index
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _warn_if_other_device(device: str | None) -> None:
    """Log a warning if DeePMD-kit does not run on the requested device."""
    env = sys.modules.get("deepmd.pt.utils.env")
    if env is None:
        return
    kind, _, index = str(device or "cuda").lower().partition(":")
    actual = env.DEVICE
    if actual.type != kind or (index and actual.index != int(index)):
        logger.warning(
            "DPA runs on %s, not on the requested %s: CUDA is unavailable, or DeePMD-kit was already "
            "loaded on another device in this Python process.",
            actual,
            device,
        )


def separate_images(atoms, gap: float):
    """Return ``atoms`` in a cell that decouples images along non-periodic directions.

    DeePMD-kit treats a cell as periodic in all three directions as soon as one
    is, so a dislocation monopole (periodic along the line only) would interact
    with its own images. The cell vectors of the non-periodic directions are
    lengthened, where needed, to leave at least ``gap`` between images. Positions
    do not change. Fully periodic and fully non-periodic structures are returned as is.

    Args:
        atoms: ASE structure.
        gap: Smallest allowed distance between images in Angstrom.
    """
    if atoms.pbc.all() or not atoms.pbc.any():
        return atoms
    cell = atoms.cell.complete()
    fractional = cell.scaled_positions(atoms.positions)
    heights = 1.0 / np.linalg.norm(cell.reciprocal(), axis=1)
    vectors = np.array(cell)
    for axis in np.flatnonzero(~atoms.pbc):
        needed = np.ptp(fractional[:, axis]) + gap / heights[axis]
        vectors[axis] *= max(1.0, needed)
    separated = atoms.copy()
    separated.set_cell(vectors, scale_atoms=False)
    return separated


@register_model(
    "dpa",
    metadata={
        "model_name": {
            "type": "str",
            "choices": list(PRETRAINED_DPA_MODELS),
            "description": "Pretrained model, downloaded on first use and cached (see ATOMDEFECTKIT_CACHE). DPA4 models are trained on OMat24 (CC-BY-NC-4.0 license); Air and Plus are more accurate and slower than Neo. DPA-4.1C-Air-OAM (CC-BY-4.0) is a small, fast model for large cells, trained on OMat24, MPtrj and sAlex.",
            "default": DEFAULT_DPA_MODEL,
        },
        "model_path": {
            "type": "str",
            "description": "Path to a local DeePMD-kit PyTorch model (.pt, .pth or .pt2). Optional, overrides model_name; use it on machines without internet access.",
        },
        "head": {
            "type": "str",
            "description": "Model branch of a multi-task model. Defaults to Omat24 for the pretrained DPA-3 models; DPA4 models have a single branch. List the branches with `dp --pt show model.pt model-branch`.",
        },
        "freeze": {
            "type": "bool",
            "choices": [True, False],
            "description": "Compile a DPA4 checkpoint to .pt2 when it is loaded. This takes up to about a minute and needs a C++ compiler, then speeds up each step, most of all for DPA-4.1C; the .pt2 file is written next to the checkpoint.",
            "default": False,
        },
    },
)
def _build(params, device=None):
    """Import DeePMD-kit and build a DPA calculator that also returns per-atom energies."""
    model_path = params.get("model_path")
    head = params.get("head")
    if model_path is None:
        name = resolve_dpa_model_name(params.get("model_name", DEFAULT_DPA_MODEL))
        head = head or PRETRAINED_DPA_MODELS[name]
    elif not Path(model_path).expanduser().is_file():
        raise ValueError(f"DPA model file not found: {model_path}")

    with _deepmd_device(device):
        from deepmd.calculator import DP

        class DPACalculator(DP):
            """DeePMD-kit calculator that also gives ``atoms.get_potential_energies()``.

            Per-atom energies are evaluated only on request, because DeePMD-kit
            computes the atomic virials with them. They sum to the total energy.
            """

            implemented_properties: ClassVar[list[str]] = [*DP.implemented_properties, "energies"]

            def calculate(self, atoms=None, properties=("energy", "forces", "stress"), system_changes=all_changes):
                atoms = self.atoms if atoms is None else atoms
                separated = separate_images(atoms, self.dp.get_rcut() + 1.0)
                self.results.pop("energies", None)
                super().calculate(separated, properties, system_changes)
                if "energies" in properties:
                    self.results["energies"] = self._per_atom_energies(separated)
                if separated is not atoms:
                    volume = atoms.cell.complete().volume
                    self.results["stress"] = self.results["stress"] * separated.cell.volume / volume
                self.atoms = atoms.copy()

            def _per_atom_energies(self, atoms) -> np.ndarray:
                outputs = self.dp.eval(
                    coords=atoms.get_positions().reshape(1, -1),
                    cells=np.asarray(atoms.cell).reshape(1, -1) if atoms.pbc.any() else None,
                    atom_types=np.array([self.type_dict[symbol] for symbol in atoms.get_chemical_symbols()]),
                    atomic=True,
                )
                return np.asarray(outputs[3], dtype=float).reshape(-1)

        path = Path(model_path).expanduser() if model_path else pretrained_dpa_path(name)
        calculator = DPACalculator(path, head=head, freeze=params.get("freeze", False))
    _warn_if_other_device(device)
    return calculator
