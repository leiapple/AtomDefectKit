"""Result objects returned by the calculations.

Each calculation returns one of these instead of writing files or figures
itself. Results convert to plain dictionaries (``to_dict``) for JSON output, and
curve-like results read and write CSV files whose names and columns match the
packaged reference data, so model and DFT data can be compared directly.

Stacking-fault and traction-separation curves live in their own modules as
:class:`~atomdefectkit.stacking_fault.StackingFaultCurve` and
:class:`~atomdefectkit.traction_separation.TractionSeparationCurve`.
"""

from __future__ import annotations

import ast
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from atomdefectkit.units import EV_PER_A3_TO_GPA

FORMATION_ENERGY_SUFFIX = "_formation_energy"


def formation_energy_key(name: str) -> str:
    """Return the saved-property key for a point defect, e.g. ``"vacancy" -> "vacancy_formation_energy"``."""
    return name if name.endswith(FORMATION_ENERGY_SUFFIX) else f"{name}{FORMATION_ENERGY_SUFFIX}"


def miller_key(miller) -> str:
    """Return the JSON key for a Miller index, e.g. ``(1, 1, 0) -> "(1, 1, 0)"``."""
    return str(tuple(int(index) for index in miller))


@dataclass
class EOSResult:
    """Energy-volume scan and Birch-Murnaghan fit for one cell.

    ``volumes`` and ``energies`` are totals for the scanned cell of ``n_atoms``
    atoms; the ``*_per_atom`` properties divide by ``n_atoms``.
    """

    volumes: np.ndarray
    energies: np.ndarray
    n_atoms: int
    e0: float
    b0: float
    b0_prime: float
    v0: float
    lattice_constant: float

    @property
    def volumes_per_atom(self) -> np.ndarray:
        return np.asarray(self.volumes) / self.n_atoms

    @property
    def energies_per_atom(self) -> np.ndarray:
        return np.asarray(self.energies) / self.n_atoms

    @property
    def bulk_modulus_gpa(self) -> float:
        return float(self.b0 * EV_PER_A3_TO_GPA)

    def to_dict(self) -> dict:
        return {
            "volumes": self.volumes_per_atom.tolist(),
            "energies": self.energies_per_atom.tolist(),
            "lattice_constant": float(self.lattice_constant),
            "bulk_modulus_GPa": self.bulk_modulus_gpa,
            "bulk_modulus_derivative": float(self.b0_prime),
            "equilibrium_volume_per_atom": float(self.v0 / self.n_atoms),
            "equilibrium_energy_per_atom": float(self.e0 / self.n_atoms),
        }


@dataclass
class ElasticResult:
    """6x6 elastic-constant matrix in GPa (Voigt notation)."""

    cij: np.ndarray
    symmetry: str = "cubic"

    def to_dict(self) -> dict:
        cij = np.asarray(self.cij, dtype=float)
        return {
            "C11": float(cij[0, 0]),
            "C12": float(cij[0, 1]),
            "C44": float(cij[3, 3]),
            "Cij": cij.tolist(),
        }


@dataclass
class PointDefectResult:
    """Point-defect formation energies in eV, keyed by defect name (e.g. ``"vacancy"``)."""

    formation_energies: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        # Vacancy first, then the order given.
        vacancy = formation_energy_key("vacancy")
        names = sorted(self.formation_energies, key=lambda name: formation_energy_key(name) != vacancy)
        return {formation_energy_key(name): float(self.formation_energies[name]) for name in names}


@dataclass
class SurfaceEnergyResult:
    """Relaxed surface energies in J/m^2, keyed by Miller index."""

    energies: dict[tuple[int, int, int], float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"surface_energies": {miller_key(miller): float(value) for miller, value in self.energies.items()}}


@dataclass
class PhononResult:
    """Phonon band structure along a high-symmetry path.

    ``distances`` and ``frequencies`` (THz) are lists with one array per path
    segment, as returned by phonopy.
    """

    distances: list
    frequencies: list
    labels_path: list[list[str]]
    formula: str
    force_constants: np.ndarray | None = None

    def to_dict(self) -> dict:
        return {
            "formula": self.formula,
            "labels_path": [list(segment) for segment in self.labels_path],
            "distances": [np.asarray(d).tolist() for d in self.distances],
            "frequencies_THz": [np.asarray(f).tolist() for f in self.frequencies],
        }

    def to_json(self, path) -> str:
        return write_json(path, self.to_dict())

    @classmethod
    def from_json(cls, path) -> PhononResult:
        data = read_json(path)
        return cls(
            distances=[np.asarray(d) for d in data["distances"]],
            frequencies=[np.asarray(f) for f in data["frequencies_THz"]],
            labels_path=data["labels_path"],
            formula=data["formula"],
        )


@dataclass
class PeierlsBarrierResult:
    """Peierls barrier along a normalized reaction coordinate, in meV per dislocation."""

    reaction_coordinate: np.ndarray
    energy_mev: np.ndarray
    label: str | None = None

    @property
    def barrier_mev(self) -> float:
        return float(np.max(self.energy_mev) - np.min(self.energy_mev))

    def to_csv(self, path) -> str:
        data = np.column_stack([self.reaction_coordinate, self.energy_mev])
        np.savetxt(path, data, delimiter=",", header="reaction_coordinate,energy_meV_per_dislocation",
                   comments="", fmt="%.10g")
        return os.fspath(path)

    @classmethod
    def from_csv(cls, path, label=None) -> PeierlsBarrierResult:
        data = np.genfromtxt(path, delimiter=",", names=True)
        return cls(data["reaction_coordinate"], data["energy_meV_per_dislocation"], label=label)


def basic_properties_dict(
    eos: EOSResult,
    elastic: ElasticResult,
    point_defects: PointDefectResult | None = None,
    surfaces: SurfaceEnergyResult | None = None,
) -> dict:
    """Combine bulk, defect and surface results in the ``basic_properties.json`` schema.

    The schema matches the packaged DFT reference files: per-atom ``volumes``
    and ``energies``, ``C11``/``C12``/``C44``, ``surface_energies`` and
    ``<defect>_formation_energy`` keys.
    """
    eos_data = eos.to_dict()
    data = {"volumes": eos_data["volumes"], "energies": eos_data["energies"], **elastic.to_dict()}
    data["surface_energies"] = surfaces.to_dict()["surface_energies"] if surfaces else {}
    if point_defects:
        data.update(point_defects.to_dict())
    return data


def load_basic_properties(data_or_path) -> dict:
    """Load a ``basic_properties.json`` mapping, converting surface keys to Miller tuples."""
    if isinstance(data_or_path, (str, os.PathLike)):
        data = read_json(data_or_path)
    else:
        data = dict(data_or_path)
    if "surface_energies" in data:
        data["surface_energies"] = {
            ast.literal_eval(key) if isinstance(key, str) else tuple(key): value
            for key, value in data["surface_energies"].items()
        }
    return data


def _to_jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path, data) -> str:
    """Write ``data`` as indented JSON, converting NumPy values. Returns the path."""
    path = os.fspath(path)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(_to_jsonable(data), file, indent=4)
    os.replace(tmp_path, path)
    return path


def read_json(path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)
