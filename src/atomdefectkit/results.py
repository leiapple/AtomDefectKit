"""Result objects returned by the calculations.

Each calculation returns one of these instead of writing files or figures
itself. Results convert to plain dictionaries (``to_dict``) for JSON output, and
curve-like results read and write CSV files whose names and columns match the
packaged reference data, so model and DFT data can be compared directly.

Output keys and CSV columns carry their unit as a suffix:

=============  =====================
Suffix         Unit
=============  =====================
``_A``         Angstrom
``_eV``        eV
``_meV``       meV
``_GPa``       GPa
``_J_per_m2``  J/m^2
``_THz``       THz
``_deg``       degrees
=============  =====================
"""

from __future__ import annotations

import ast
import json
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from atomdefectkit.units import EV_PER_A3_TO_GPA, GPA_A_TO_J_PER_M2
from atomdefectkit.utils.deprecation import renamed_kwargs

FORMATION_ENERGY_SUFFIX = "_formation_energy"


def formation_energy_key(name: str) -> str:
    """Return the saved-property key for a point defect, e.g. ``"vacancy" -> "vacancy_formation_energy"``."""
    return name if name.endswith(FORMATION_ENERGY_SUFFIX) else f"{name}{FORMATION_ENERGY_SUFFIX}"


def miller_json_key(miller) -> str:
    """Return the JSON key for a Miller index, e.g. ``(1, 1, 0) -> "(1, 1, 0)"``.

    Signs are kept; for file names use :func:`atomdefectkit.data.miller_file_label`.
    """
    return str(tuple(int(index) for index in miller))


def miller_key(miller) -> str:
    """Deprecated alias of :func:`miller_json_key`."""
    warnings.warn("miller_key is deprecated; use miller_json_key", DeprecationWarning, stacklevel=2)
    return miller_json_key(miller)


def _integrate_trapezoid(y, x) -> float:
    """Integrate ``y(x)``; ``np.trapz`` is kept for the NumPy 1.26 used by some backends."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def write_csv(path, columns: Mapping[str, np.ndarray]) -> str:
    """Write equal-length columns as CSV with a header row.

    Args:
        path: Output path.
        columns: Column name mapped to its values, in output order.

    Returns:
        str: The saved path.
    """
    names = list(columns)
    data = np.column_stack([np.asarray(columns[name], dtype=float) for name in names])
    np.savetxt(path, data, delimiter=",", header=",".join(names), comments="", fmt="%.10g")
    return os.fspath(path)


def read_csv(path, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Read a numeric CSV written by :func:`write_csv`, with or without a header row.

    Args:
        path: CSV path.
        names: Column names to use. Required for files without a header row;
            for files with one, they replace the names in the file.

    Returns:
        dict[str, np.ndarray]: Column name mapped to its values.

    Raises:
        ValueError: If the file has no header and ``names`` is not given, or
            the number of names does not match the number of columns.
    """
    with open(path, encoding="utf-8") as file:
        first = file.readline().strip()
    try:
        float(first.split(",")[0])
        header = None
    except ValueError:
        header = [name.strip() for name in first.split(",")]
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=0 if header is None else 1))
    names = list(names) if names is not None else header
    if names is None:
        raise ValueError(f"{os.fspath(path)} has no header row; pass the column names.")
    if len(names) != data.shape[1]:
        raise ValueError(f"Expected {len(names)} columns in {os.fspath(path)}, found {data.shape[1]}.")
    return {name: data[:, i] for i, name in enumerate(names)}


def _deprecated_alias(old: str, new: str):
    def getter(self):
        warnings.warn(f"{type(self).__name__}.{old} is deprecated; use .{new}.", DeprecationWarning, stacklevel=2)
        return getattr(self, new)

    return property(getter, doc=f"Deprecated alias of ``{new}``.")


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
        """Scanned volumes in Angstrom^3/atom."""
        return np.asarray(self.volumes) / self.n_atoms

    @property
    def energies_per_atom(self) -> np.ndarray:
        """Scanned energies in eV/atom."""
        return np.asarray(self.energies) / self.n_atoms

    @property
    def bulk_modulus_gpa(self) -> float:
        """Bulk modulus ``b0`` converted from eV/Angstrom^3 to GPa."""
        return float(self.b0 * EV_PER_A3_TO_GPA)

    def to_dict(self) -> dict:
        """Return the scan per atom and the fitted parameters as plain Python types."""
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
        """Return C11, C12, C44 in GPa and the full matrix as plain Python types."""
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
        """Return formation energies in eV, vacancy first."""
        # Vacancy first, then the order given.
        vacancy = formation_energy_key("vacancy")
        names = sorted(self.formation_energies, key=lambda name: formation_energy_key(name) != vacancy)
        return {formation_energy_key(name): float(self.formation_energies[name]) for name in names}


@dataclass
class SurfaceEnergyResult:
    """Relaxed surface energies in J/m^2, keyed by Miller index."""

    energies: dict[tuple[int, int, int], float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return surface energies in J/m^2 keyed by Miller label."""
        return {"surface_energies": {miller_json_key(miller): float(value) for miller, value in self.energies.items()}}


@dataclass
class PhononResult:
    """Phonon band structure along a high-symmetry path.

    ``distances`` and ``frequencies`` (THz) are lists with one array per path
    segment, as returned by phonopy. ``band_path`` holds the special-point
    labels of each segment, e.g. ``[["N", "G", "H", "P", "G"]]``.
    """

    distances: list
    frequencies: list
    band_path: list[list[str]]
    formula: str
    force_constants: np.ndarray | None = None

    labels_path = _deprecated_alias("labels_path", "band_path")

    def to_dict(self) -> dict:
        """Return the band structure as plain Python types (force constants are not included)."""
        return {
            "formula": self.formula,
            "band_path": [list(segment) for segment in self.band_path],
            "distances": [np.asarray(d).tolist() for d in self.distances],
            "frequencies_THz": [np.asarray(f).tolist() for f in self.frequencies],
        }

    def to_json(self, path) -> str:
        """Write :meth:`to_dict` to ``path`` as JSON and return the path."""
        return write_json(path, self.to_dict())

    @classmethod
    def from_json(cls, path) -> PhononResult:
        """Read a result written by :meth:`to_json`."""
        data = read_json(path)
        return cls(
            distances=[np.asarray(d) for d in data["distances"]],
            frequencies=[np.asarray(f) for f in data["frequencies_THz"]],
            band_path=data["band_path"] if "band_path" in data else data["labels_path"],
            formula=data["formula"],
        )


@dataclass
class PeierlsBarrierResult:
    """Peierls barrier along a normalized reaction coordinate, in meV per dislocation."""

    reaction_coordinate: np.ndarray
    energies_mev: np.ndarray
    label: str | None = None

    #: CSV columns, shared with the packaged reference format.
    CSV_COLUMNS = ("reaction_coordinate", "energy_meV_per_dislocation")

    energy_mev = _deprecated_alias("energy_mev", "energies_mev")

    @property
    def barrier_mev(self) -> float:
        """Return the barrier height (maximum minus minimum) in meV per dislocation."""
        return float(np.max(self.energies_mev) - np.min(self.energies_mev))

    def to_csv(self, path) -> str:
        """Write ``reaction_coordinate,energy_meV_per_dislocation`` columns and return the path."""
        return write_csv(path, dict(zip(self.CSV_COLUMNS, (self.reaction_coordinate, self.energies_mev), strict=True)))

    @classmethod
    def from_csv(cls, path, label=None) -> PeierlsBarrierResult:
        """Read a CSV written by :meth:`to_csv`."""
        data = read_csv(path)
        return cls(data["reaction_coordinate"], data["energy_meV_per_dislocation"], label=label)


@dataclass
class StackingFaultCurve:
    """Generalized stacking-fault curve.

    ``energies`` returned by :class:`~atomdefectkit.stacking_fault.StackingFaultWorkflow`
    are in J/m^2 relative to the unfaulted slab, with ``area=None``. When ``area``
    is given, :meth:`normalized_energies` divides by it, for curves stored as
    total energies.
    """

    reaction_coordinate: np.ndarray
    energies: np.ndarray
    area: float | None = None
    label: str | None = None

    #: CSV columns, shared with the packaged reference curves.
    CSV_COLUMNS = ("reaction_coordinate", "energy_J_per_m2")

    displacements = _deprecated_alias("displacements", "reaction_coordinate")

    @classmethod
    @renamed_kwargs(displacements="reaction_coordinate")
    def from_arrays(cls, reaction_coordinate, energies, area=None, label=None) -> StackingFaultCurve:
        """Build a curve from array-like inputs.

        Args:
            reaction_coordinate: Normalized position along the slip path.
            energies: Energies at each point.
            area: Optional interfacial area used for normalization.
            label: Optional label, e.g. the model name.

        Returns:
            StackingFaultCurve: Curve backed by NumPy arrays.
        """
        return cls(
            np.asarray(reaction_coordinate, dtype=float), np.asarray(energies, dtype=float), area=area, label=label
        )

    def to_csv(self, path) -> str:
        """Write ``reaction_coordinate,energy_J_per_m2`` columns, the packaged reference format."""
        energies = self.energies / self.area if self.area else self.energies
        return write_csv(path, dict(zip(self.CSV_COLUMNS, (self.reaction_coordinate, energies), strict=True)))

    @classmethod
    def from_csv(cls, path, label=None) -> StackingFaultCurve:
        """Read a two-column CSV (reaction coordinate, energy in J/m^2), with or without a header.

        Reads files written by :meth:`to_csv` and the packaged reference curves.
        """
        data = read_csv(path, names=cls.CSV_COLUMNS)
        return cls.from_arrays(*(data[name] for name in cls.CSV_COLUMNS), label=label)

    def normalized_energies(self) -> np.ndarray:
        """Return the energies shifted so the minimum is zero, divided by ``area`` if it is set."""
        values = self.energies - np.min(self.energies)
        if self.area is not None:
            return values / self.area
        return values

    def unstable_fault_energy(self) -> float:
        """Return the maximum of :meth:`normalized_energies`."""
        return float(np.max(self.normalized_energies()))

    def intrinsic_fault_energy(self) -> float:
        """Return the minimum of :meth:`normalized_energies` away from the two endpoints."""
        energies = self.normalized_energies()
        if len(energies) < 3:
            return float(np.min(energies))
        return float(np.min(energies[1:-1]))


@dataclass
class GammaSurface:
    """Two-dimensional generalized stacking-fault energy (gamma surface).

    The upper half of a slab is translated by ``u * vectors[0] + v * vectors[1]``
    for fractional coordinates ``u, v`` in ``[0, 1]``. Both in-plane vectors are
    periods of the slip plane, so the surface is periodic and the last row and
    column repeat the first.

    Args:
        u: Fractional coordinates along ``vectors[0]``, shape ``(n_u + 1,)``.
        v: Fractional coordinates along ``vectors[1]``, shape ``(n_v + 1,)``.
        energies: Energies in J/m^2 relative to the unfaulted slab, shape
            ``(n_u + 1, n_v + 1)``.
        vectors: In-plane period vectors in Angstrom, shape ``(2, 3)``, in the
            oriented slab frame (fault-plane normal along z).
        plane: Slip-plane Miller index.
        directions: Miller indices of the two in-plane vectors.
        label: Optional label, e.g. the model name.
    """

    u: np.ndarray
    v: np.ndarray
    energies: np.ndarray
    vectors: np.ndarray
    plane: tuple | None = None
    directions: tuple | None = None
    label: str | None = None

    CSV_COLUMNS: ClassVar[tuple[str, ...]] = ("u", "v", "x_A", "y_A", "energy_J_per_m2")

    def __post_init__(self) -> None:
        self.u = np.asarray(self.u, dtype=float)
        self.v = np.asarray(self.v, dtype=float)
        self.energies = np.asarray(self.energies, dtype=float)
        self.vectors = np.asarray(self.vectors, dtype=float)
        if self.energies.shape != (len(self.u), len(self.v)):
            raise ValueError("energies must have shape (len(u), len(v)).")
        if self.vectors.shape != (2, 3):
            raise ValueError("vectors must have shape (2, 3).")

    def cartesian_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the in-plane Cartesian ``x, y`` grids in Angstrom, shaped like ``energies``."""
        uu, vv = np.meshgrid(self.u, self.v, indexing="ij")
        points = uu[..., None] * self.vectors[0] + vv[..., None] * self.vectors[1]
        return points[..., 0], points[..., 1]

    def energy_at(self, u: float, v: float) -> float:
        """Interpolate the energy in J/m^2 at fractional ``(u, v)``, using periodicity."""
        from scipy.interpolate import RegularGridInterpolator

        interpolator = RegularGridInterpolator((self.u, self.v), self.energies)
        return float(interpolator([[u % 1.0, v % 1.0]])[0])

    def line(self, start, end, n_points: int = 41) -> StackingFaultCurve:
        """Cut a straight path through the surface, e.g. ``(0, 0)`` to ``(0.5, 0.5)``.

        Args:
            start: Fractional ``(u, v)`` start point.
            end: Fractional ``(u, v)`` end point.
            n_points: Number of points along the path.

        Returns:
            StackingFaultCurve: Interpolated energies in J/m^2 against the
            normalized reaction coordinate.
        """
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        coords = np.linspace(0.0, 1.0, n_points)
        energies = [self.energy_at(*(start + t * (end - start))) for t in coords]
        return StackingFaultCurve.from_arrays(coords, energies, label=self.label)

    @property
    def max_energy(self) -> float:
        """Return the largest energy on the grid in J/m^2."""
        return float(self.energies.max())

    def to_csv(self, path) -> str:
        """Write one row per grid point: ``u, v, x_A, y_A, energy_J_per_m2``."""
        uu, vv = np.meshgrid(self.u, self.v, indexing="ij")
        x, y = self.cartesian_grid()
        values = (uu, vv, x, y, self.energies)
        return write_csv(path, {name: value.ravel() for name, value in zip(self.CSV_COLUMNS, values, strict=True)})

    @classmethod
    def from_csv(cls, path, vectors, label=None, plane=None, directions=None) -> GammaSurface:
        """Read a surface written by :meth:`to_csv`; ``vectors`` are the in-plane periods in Angstrom."""
        data = read_csv(path)
        u = np.unique(data["u"])
        v = np.unique(data["v"])
        energies = np.full((len(u), len(v)), np.nan)
        iu = np.searchsorted(u, data["u"])
        iv = np.searchsorted(v, data["v"])
        energies[iu, iv] = data["energy_J_per_m2"]
        return cls(u, v, energies, vectors, plane=plane, directions=directions, label=label)

    def to_dict(self) -> dict:
        """Return the surface as plain lists for JSON output."""
        return {
            "plane": None if self.plane is None else list(self.plane),
            "directions": None if self.directions is None else [list(d) for d in self.directions],
            "vectors_A": self.vectors.tolist(),
            "u": self.u.tolist(),
            "v": self.v.tolist(),
            "energy_J_per_m2": self.energies.tolist(),
        }


def midpoint_tractions(separations, energies, area) -> tuple[np.ndarray, np.ndarray]:
    """Return normal tractions of an opening path by finite differences.

    The traction between two samples is ``dE / (area * d(separation))``, placed
    at the midpoint separation. A zero traction at zero separation is prepended,
    as in the packaged reference curves.

    Args:
        separations: Gap openings in Angstrom, increasing.
        energies: Total energies in eV.
        area: In-plane cross-section in Angstrom^2.

    Returns:
        tuple[np.ndarray, np.ndarray]: Separations in Angstrom and tractions in GPa.
    """
    separations = np.asarray(separations, dtype=float)
    energies = np.asarray(energies, dtype=float)
    midpoints = 0.5 * (separations[1:] + separations[:-1])
    tractions = EV_PER_A3_TO_GPA * np.diff(energies) / (float(area) * np.diff(separations))
    return np.insert(midpoints, 0, 0.0), np.insert(tractions, 0, 0.0)


def surface_energy_from_tractions(midpoint_separations, tractions) -> float:
    """Return the traction integral in J/m^2, halved for the two new surfaces."""
    return _integrate_trapezoid(tractions, midpoint_separations) * GPA_A_TO_J_PER_M2 / 2.0


@dataclass
class TractionSeparationCurve:
    """Energy against separation for a cohesive opening path.

    With ``area`` set, :meth:`tractions`, :attr:`sigma_max_gpa` and
    :attr:`surface_energy_j_per_m2` use the same definitions as
    :class:`TractionSeparationResult`.
    """

    separations: np.ndarray
    energies: np.ndarray
    area: float | None = None

    separation = _deprecated_alias("separation", "separations")
    energy = _deprecated_alias("energy", "energies")

    @classmethod
    @renamed_kwargs(separation="separations", energy="energies")
    def from_arrays(cls, separations, energies, area=None) -> TractionSeparationCurve:
        """Build a curve from array-like separations (Angstrom), energies (eV) and an optional area."""
        return cls(np.asarray(separations, dtype=float), np.asarray(energies, dtype=float), area=area)

    def tractions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return midpoint separations (Angstrom) and tractions (GPa); see :func:`midpoint_tractions`.

        Raises:
            ValueError: If ``area`` is not set.
        """
        if self.area is None:
            raise ValueError("Tractions in GPa need the cross-section: set area.")
        return midpoint_tractions(self.separations, self.energies, self.area)

    @property
    def sigma_max_gpa(self) -> float:
        """Peak traction in GPa."""
        return float(np.max(self.tractions()[1]))

    @property
    def surface_energy_j_per_m2(self) -> float:
        """Surface energy from the traction integral, halved for the two surfaces, in J/m^2."""
        return surface_energy_from_tractions(*self.tractions())

    def traction(self) -> np.ndarray:
        """Deprecated: ``dE/d(separation)`` in eV/Angstrom by ``np.gradient``; use :meth:`tractions`."""
        warnings.warn("traction() is deprecated; use tractions() (GPa)", DeprecationWarning, stacklevel=2)
        return np.gradient(self.energies, self.separations)

    def peak_traction(self) -> float:
        """Deprecated: maximum of :meth:`traction`; use :attr:`sigma_max_gpa`."""
        warnings.warn("peak_traction() is deprecated; use sigma_max_gpa", DeprecationWarning, stacklevel=2)
        return float(np.max(np.gradient(self.energies, self.separations)))

    def work_of_separation(self) -> float:
        """Deprecated: ``max(E - min(E))`` per area; use :attr:`surface_energy_j_per_m2`."""
        warnings.warn(
            "work_of_separation() is deprecated; use surface_energy_j_per_m2", DeprecationWarning, stacklevel=2
        )
        values = self.energies - np.min(self.energies)
        if self.area is not None:
            values = values / self.area
        return float(np.max(values))


@dataclass
class TractionSeparationResult:
    """Pure-slab traction-separation scan.

    Attributes:
        separations: Imposed gap openings in Angstrom.
        energies: Total energies at each opening in eV.
        area: In-plane cross-section in Angstrom^2.
        midpoint_separations: Separations at which tractions are given, in
            Angstrom, starting with 0.
        tractions: Normal tractions in GPa, starting with 0.
        label: Optional label, e.g. the model name.
    """

    separations: np.ndarray
    energies: np.ndarray
    area: float
    midpoint_separations: np.ndarray
    tractions: np.ndarray
    label: str | None = None

    #: CSV columns, shared with the packaged reference curves.
    CSV_COLUMNS = ("separation", "traction")

    @property
    def sigma_max_gpa(self) -> float:
        """Return the peak traction in GPa."""
        return float(np.max(self.tractions))

    @property
    def surface_energy_j_per_m2(self) -> float:
        """Return the surface energy from the traction integral, halved for the two surfaces, in J/m^2."""
        return surface_energy_from_tractions(self.midpoint_separations, self.tractions)

    @property
    def curve(self) -> TractionSeparationCurve:
        """Return the energy-separation curve."""
        return TractionSeparationCurve.from_arrays(self.separations, self.energies, area=self.area)

    def to_dict(self) -> dict:
        """Return the scan with unit-suffixed keys."""
        return {
            "separation_A": self.midpoint_separations,
            "traction_GPa": self.tractions,
            "sigma_max_GPa": self.sigma_max_gpa,
            "surface_energy_J_per_m2": self.surface_energy_j_per_m2,
        }

    def to_csv(self, path) -> str:
        """Write ``separation,traction`` columns (Angstrom, GPa), the packaged reference format."""
        return write_csv(path, dict(zip(self.CSV_COLUMNS, (self.midpoint_separations, self.tractions), strict=True)))

    _LEGACY_KEYS: ClassVar[dict[str, str]] = {
        "separation": "separations",
        "energy": "energies",
        "midpoint_separation": "midpoint_separations",
        "traction": "tractions",
        "curve": "curve",
        "sigma_max_GPa": "sigma_max_gpa",
        "surface_energy_J_m2": "surface_energy_j_per_m2",
    }

    def __getitem__(self, key):
        """Deprecated dictionary access, e.g. ``result["traction"]``; use the attributes."""
        if key == "area":
            value = np.full(len(self.separations), self.area)
        elif key in self._LEGACY_KEYS:
            value = getattr(self, self._LEGACY_KEYS[key])
        else:
            raise KeyError(key)
        warnings.warn(
            "Dictionary access to traction-separation results is deprecated; use the attributes, "
            f"e.g. .{self._LEGACY_KEYS.get(key, 'area')}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return value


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


#: Marker for values that :func:`to_jsonable` drops with ``drop_unknown=True``.
_DROP = object()


def to_jsonable(value, drop_unknown: bool = False):
    """Return ``value`` with NumPy arrays and scalars converted to plain Python.

    Args:
        value: Nested mappings, sequences, NumPy values, paths and scalars.
        drop_unknown: Leave out values that cannot be converted (e.g. ``Atoms``
            or workflow objects) instead of passing them through unchanged.

    Returns:
        The converted value.
    """
    if isinstance(value, Mapping):
        items = {str(key): to_jsonable(item, drop_unknown) for key, item in value.items()}
        return {key: item for key, item in items.items() if item is not _DROP}
    if isinstance(value, (list, tuple)):
        return [item for item in (to_jsonable(v, drop_unknown) for v in value) if item is not _DROP]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if not drop_unknown or value is None or isinstance(value, (bool, int, float, str)):
        return value
    return _DROP


def write_json(path, data) -> str:
    """Write ``data`` as indented JSON, converting NumPy values. Returns the path."""
    path = os.fspath(path)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(to_jsonable(data), file, indent=4)
    os.replace(tmp_path, path)
    return path


def read_json(path) -> dict:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)
