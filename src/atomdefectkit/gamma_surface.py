"""Generalized stacking-fault (gamma) surfaces with the tilt-cell method.

A fully periodic bulk cell is oriented so that the slip plane is the xy plane.
A fault at the periodic boundary is created by adding an in-plane translation
to the third cell vector (Vitek's tilt-cell method), rather than by moving the
atoms of a free-surface slab. Atoms then relax only along the plane normal,
and the fault energy is the energy change divided by the in-plane area.

This follows La Rosa et al., Acta Mater. 301 (2025) 121561, Appendix A.1:
40 (110) layers, shear applied through the box shape, relaxation only out of
plane.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from math import gcd

import numpy as np
from ase.build import make_supercell
from ase.constraints import FixedLine
from ase.io import write

from atomdefectkit.plotting import DEFAULT_LABEL
from atomdefectkit.results import GammaSurface, StackingFaultCurve
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow, safe_label

#: Layers in the tilt cell used by La Rosa et al. (2025) for (110).
DEFAULT_N_LAYERS = 40

#: Grid divisions per in-plane period.
DEFAULT_GRID = 16

#: Maximum optimizer steps per relaxation.
DEFAULT_MAX_STEPS = 2000


def _reduce(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=int)
    divisor = 0
    for component in vector:
        divisor = gcd(divisor, int(abs(component)))
    return vector // max(divisor, 1)


def oriented_cell(bulk, direction, transverse_direction, plane, n_layers: int = DEFAULT_N_LAYERS):
    """Return a periodic cell with ``direction`` along x and ``plane`` normal along z.

    The cell vectors are ``direction``, ``transverse_direction`` and a multiple
    of the plane normal, all lattice vectors of the cubic conventional cell in
    ``bulk``. The normal vector is repeated until the cell holds at least
    ``n_layers`` atomic planes.

    Args:
        bulk: Conventional cubic cell (e.g. the two-atom B2 cell).
        direction: First in-plane lattice vector, in units of the cubic cell.
        transverse_direction: Second in-plane lattice vector.
        plane: Miller index of the slip plane.
        n_layers: Minimum number of atomic planes along the normal.

    Returns:
        ase.Atoms: Oriented cell with a lower-triangular cell matrix.
    """
    direction = np.asarray(direction, dtype=int)
    transverse = np.asarray(transverse_direction, dtype=int)
    normal = _reduce(plane)
    if np.dot(direction, normal) != 0 or np.dot(transverse, normal) != 0:
        raise ValueError("direction and transverse_direction must lie in the slip plane.")
    if not np.any(np.cross(direction, transverse)):
        raise ValueError("direction and transverse_direction must not be parallel.")
    if np.dot(np.cross(direction, transverse), normal) < 0:
        normal = -normal

    def build(repeats):
        atoms = make_supercell(bulk, np.array([direction, transverse, repeats * normal]), wrap=True)
        cell, _ = atoms.cell.standard_form()
        atoms.set_cell(cell, scale_atoms=True)
        atoms.wrap()
        return atoms

    period = build(1)
    layers_per_period = count_layers(period)
    repeats = max(1, int(np.ceil(n_layers / layers_per_period)))
    return build(repeats)


def count_layers(atoms, tolerance: float = 1e-3) -> int:
    """Count distinct atomic planes along z."""
    z = np.sort(atoms.positions[:, 2] % atoms.cell[2, 2])
    return int(1 + np.sum(np.diff(z) > tolerance))


def mirror_symmetry(n_u: int, n_v: int) -> Callable[[int, int], tuple[int, int]]:
    """Map a grid point to its image under the mirrors ``u -> -u`` and ``v -> -v``.

    Valid when both in-plane vectors lie along mirror lines of the slip plane,
    as for (1-10) with ``[001]`` and ``[-1-10]`` in B2 or BCC.
    """

    def mapping(i: int, j: int) -> tuple[int, int]:
        return min(i, n_u - i), min(j, n_v - j)

    return mapping


class GammaSurfaceWorkflow(CalculatorWorkflow):
    """Compute gamma surfaces and gamma lines in a periodic tilt cell."""

    def __init__(
        self,
        atoms,
        calculator,
        plane: Sequence[int],
        direction: Sequence[int],
        transverse_direction: Sequence[int],
        *,
        n_layers: int = DEFAULT_N_LAYERS,
        material: str | None = None,
        label: str = DEFAULT_LABEL,
        optimizer: str = "FIRE",
        working_dir: str = ".",
    ) -> None:
        """Build the oriented tilt cell.

        Args:
            atoms: Conventional cubic bulk cell at the target lattice constant.
            calculator: ASE calculator.
            plane: Slip-plane Miller index.
            direction: First in-plane period ``a1`` (lattice units).
            transverse_direction: Second in-plane period ``a2``.
            n_layers: Minimum number of atomic planes in the cell.
            material: Name used in file names. Defaults to the formula of ``atoms``.
            label: Label stored on results, e.g. the model name.
            optimizer: ASE optimizer name.
            working_dir: Directory for logs and trajectories.
        """
        self.plane = tuple(int(x) for x in plane)
        self.direction = tuple(int(x) for x in direction)
        self.transverse_direction = tuple(int(x) for x in transverse_direction)
        self.cell = oriented_cell(atoms, direction, transverse_direction, plane, n_layers)
        self.n_layers = count_layers(self.cell)
        self.calculator = calculator
        self.material = material or atoms.get_chemical_formula()
        self.label = label
        self.optimizer = normalize_optimizer_name(optimizer)
        self.init_working_dir(working_dir)
        self.area = float(np.linalg.norm(np.cross(self.cell.cell[0], self.cell.cell[1])))
        self._reference_energy = None

    @property
    def vectors(self) -> np.ndarray:
        """In-plane periods ``a1, a2`` in Angstrom."""
        return np.array(self.cell.cell[:2])

    def faulted_cell(self, u: float, v: float):
        """Return the unrelaxed tilt cell with fault vector ``u * a1 + v * a2``."""
        faulted = self.cell.copy()
        cell = np.array(faulted.cell)
        cell[2] += u * cell[0] + v * cell[1]
        faulted.set_cell(cell, scale_atoms=False)
        return faulted

    def _relaxed(self, u, v, fmax, max_steps, logfile):
        faulted = self.faulted_cell(u, v)
        faulted.set_constraint(FixedLine(indices=list(range(len(faulted))), direction=[0.0, 0.0, 1.0]))
        relax(
            faulted,
            self.calculator,
            optimizer=self.optimizer,
            fmax=fmax,
            steps=max_steps,
            logfile=None if logfile is None else self.path(logfile),
        )
        return faulted, float(faulted.get_potential_energy())

    def reference_energy(self, fmax=1e-3, max_steps=DEFAULT_MAX_STEPS) -> float:
        """Energy of the unfaulted cell in eV (cached)."""
        if self._reference_energy is None:
            _, self._reference_energy = self._relaxed(0.0, 0.0, fmax, max_steps, "gamma_reference.log")
        return self._reference_energy

    def fault_energy(self, u: float, v: float, fmax=1e-3, max_steps=DEFAULT_MAX_STEPS, logfile=None) -> float:
        """Relaxed fault energy in J/m^2 at fractional fault vector ``(u, v)``."""
        _, energy = self._relaxed(u, v, fmax, max_steps, logfile)
        return EV_PER_A2_TO_J_PER_M2 * (energy - self.reference_energy(fmax, max_steps)) / self.area

    def calculate_surface(
        self,
        n_u: int = DEFAULT_GRID,
        n_v: int = DEFAULT_GRID,
        *,
        fmax: float = 1e-3,
        max_steps: int = DEFAULT_MAX_STEPS,
        symmetry: Callable[[int, int], tuple[int, int]] | None = None,
        write_xyz: bool = False,
    ) -> GammaSurface:
        """Compute the gamma surface on an ``(n_u + 1) x (n_v + 1)`` grid.

        Args:
            n_u: Divisions along ``a1``.
            n_v: Divisions along ``a2``.
            fmax: Force tolerance in eV/Angstrom.
            max_steps: Maximum optimizer steps per point.
            symmetry: Optional ``(i, j) -> (i', j')`` map to an equivalent grid
                point, e.g. :func:`mirror_symmetry`; equivalent points are
                computed once.
            write_xyz: Append each relaxed cell to an extended XYZ file.

        Returns:
            GammaSurface: Energies in J/m^2; the last row and column repeat the first.
        """
        if n_u < 1 or n_v < 1:
            raise ValueError("n_u and n_v must be positive integers.")
        xyz_path = self.path(f"gamma_surface_{safe_label(self.material)}_{'-'.join(map(str, self.plane))}.xyz")
        if write_xyz and os.path.exists(xyz_path):
            os.remove(xyz_path)
        reference = self.reference_energy(fmax, max_steps)

        energies = np.full((n_u + 1, n_v + 1), np.nan)
        for i in range(n_u):
            for j in range(n_v):
                if symmetry is not None:
                    ii, jj = symmetry(i, j)
                    ii, jj = ii % n_u, jj % n_v
                    if np.isfinite(energies[ii, jj]):
                        energies[i, j] = energies[ii, jj]
                        continue
                if i == 0 and j == 0:
                    energies[i, j] = 0.0
                    continue
                faulted, energy = self._relaxed(i / n_u, j / n_v, fmax, max_steps, f"gamma_{i}_{j}.log")
                energies[i, j] = EV_PER_A2_TO_J_PER_M2 * (energy - reference) / self.area
                if write_xyz:
                    clean = faulted.copy()
                    clean.calc = None
                    clean.constraints = []
                    write(xyz_path, clean, append=True)
        energies[n_u, :] = energies[0, :]
        energies[:, n_v] = energies[:, 0]
        return GammaSurface(
            u=np.linspace(0.0, 1.0, n_u + 1),
            v=np.linspace(0.0, 1.0, n_v + 1),
            energies=energies,
            vectors=self.vectors,
            plane=self.plane,
            directions=(self.direction, self.transverse_direction),
            label=self.label,
        )

    def calculate_path(
        self,
        end: Sequence[float],
        n_points: int = 20,
        *,
        start: Sequence[float] = (0.0, 0.0),
        fmax: float = 1e-3,
        max_steps: int = DEFAULT_MAX_STEPS,
        label: str | None = None,
    ) -> StackingFaultCurve:
        """Compute a straight gamma line from ``start`` to ``end`` in fractional ``(u, v)``.

        Returns:
            StackingFaultCurve: ``n_points + 1`` energies in J/m^2 against the
            normalized reaction coordinate.
        """
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        coords = np.linspace(0.0, 1.0, n_points + 1)
        energies = [
            self.fault_energy(*(start + t * (end - start)), fmax=fmax, max_steps=max_steps)
            for t in coords
        ]
        return StackingFaultCurve.from_arrays(coords, energies, label=label or self.label)


__all__ = [
    "GammaSurfaceWorkflow",
    "count_layers",
    "mirror_symmetry",
    "oriented_cell",
]
