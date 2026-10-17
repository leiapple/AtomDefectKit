"""Solute--screw-dislocation interaction energies in BCC metals.

The interaction energy of ``n`` solutes ``X`` with a dislocation is

    E_int = [E(disl + n X) - E(disl)] / n - [E(ref + X) - E(ref)]

in eV per solute; negative values mean attraction. The reference term is the
same solute in a dislocation-free cell: for substitutional solutes the perfect
base cell of the dipole with the same atoms replaced; for interstitials either
the isolated bulk octahedral insertion energy (``"bulk_octahedral"``, default)
or the octahedral insertion energy in the perfect base cell
(``"same_cell"``).

Sites are defined relative to the dislocation cores, which are located with a
Burgers circuit around every triangle of atomic columns. Positions are given
in a core frame ``(dx/a0, dy/a0, dz/b)`` whose origin is the centroid of the
three core columns (``dz`` relative to the lone-vertex column). The frame of
the negative core is mirrored in ``y``, so one offset describes the
equivalent site at both cores of the dipole.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import Atom, Atoms
from ase.build import bulk
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from scipy.spatial import Delaunay

from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.data import reference_path
from atomdefectkit.screw import BCCScrewDislocation
from atomdefectkit.utils.optimizers import relax
from atomdefectkit.utils.paths import CalculatorWorkflow

logger = logging.getLogger(__name__)

#: Named interstitial sites in the core frame ``(dx/a0, dy/a0, dz/b)``. They
#: reproduce the prismatic (P) and O(5) sites used for C/N/O in W.
CORE_SITES = {
    "P": (-0.0037, -0.1220, 0.5),
    "O5": (0.8280, 0.5892, 0.5),
}

INTERSTITIAL_REFERENCES = ("bulk_octahedral", "same_cell")


@dataclass(frozen=True)
class EnergyCycle:
    """The four energies that define a solute--dislocation interaction energy."""

    e_dislocation: float
    e_dislocation_solute: float
    e_reference: float
    e_reference_solute: float
    n_solutes: int = 1

    @property
    def interaction_energy(self) -> float:
        """Return the interaction energy in eV/solute (negative = attraction)."""
        if self.n_solutes < 1:
            raise ValueError("n_solutes must be at least 1.")
        return (
            (self.e_dislocation_solute - self.e_dislocation) / self.n_solutes
            - (self.e_reference_solute - self.e_reference) / self.n_solutes
        )


@dataclass(frozen=True)
class ScrewCore:
    """A located screw-dislocation core in the dipole cell."""

    center: np.ndarray
    sign: int
    column_atoms: tuple[int, int, int]
    lone_vertex_atom: int

    def frame_offset(self, offset_xy: np.ndarray) -> np.ndarray:
        """Convert a lab-frame in-plane offset into this core's frame (mirror for sign < 0)."""
        offset_xy = np.asarray(offset_xy, dtype=float)
        return offset_xy * np.array([1.0, 1.0 if self.sign > 0 else -1.0])


def _in_plane_offsets(points: np.ndarray, origin: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Minimum-image in-plane vectors from ``origin`` to ``points`` (line along z)."""
    points = np.atleast_2d(points)
    delta = np.zeros((len(points), 3))
    delta[:, :2] = points[:, :2] - np.asarray(origin)[:2]
    frac = np.linalg.solve(cell.T, delta.T).T
    frac[:, :2] -= np.rint(frac[:, :2])
    return (frac @ cell)[:, :2]


def _columns(base: Atoms, decimals: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Group the atoms of a perfect <111> cell into columns along the line.

    Returns:
        tuple: Representative atom index of each column (lowest z) and the
        column index of every atom.
    """
    keys = np.round(base.positions[:, :2], decimals)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    representatives = np.array(
        [np.flatnonzero(inverse == column)[np.argmin(base.positions[inverse == column, 2])]
         for column in range(inverse.max() + 1)]
    )
    return representatives, inverse


def locate_screw_cores(base: Atoms, dislocated: Atoms, burgers: float) -> list[ScrewCore]:
    """Locate screw cores as the column triangles with a closed Burgers circuit.

    Args:
        base: Perfect reference cell (atom order matching ``dislocated``).
        dislocated: Cell containing the dislocations (relaxed or not).
        burgers: Burgers-vector length in Angstrom.

    Returns:
        list[ScrewCore]: One entry per core, positive sign first.
    """
    representatives, column_of = _columns(base)
    xy = base.positions[representatives, :2]
    uz = dislocated.positions[representatives, 2] - base.positions[representatives, 2]

    cell2 = base.cell.array[:2, :2]
    tilt = dislocated.cell.array[:2, 2] - base.cell.array[:2, 2]
    images = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    points = np.vstack([xy + i * cell2[0] + j * cell2[1] for i, j in images])
    displacement = np.concatenate([uz + i * tilt[0] + j * tilt[1] for i, j in images])
    column_ids = np.tile(np.arange(len(xy)), len(images))

    inverse_cell = np.linalg.inv(cell2.T)
    cores = []
    for triangle in Delaunay(points).simplices:
        centroid = points[triangle].mean(axis=0)
        frac = inverse_cell @ centroid
        if not np.all((frac >= 0.0) & (frac < 1.0)):
            continue
        circulation = 0.0
        for first, second in ((0, 1), (1, 2), (2, 0)):
            step = displacement[triangle[second]] - displacement[triangle[first]]
            circulation += step - burgers * np.rint(step / burgers)
        if abs(abs(circulation) - burgers) > 0.3 * burgers:
            continue
        atoms = tuple(int(representatives[column_ids[vertex]]) for vertex in triangle)
        offsets = points[triangle] - centroid
        lone = atoms[int(np.argmin(np.abs(offsets[:, 0])))]
        cores.append(ScrewCore(centroid, int(np.sign(circulation)), atoms, lone))
    return sorted(cores, key=lambda core: -core.sign)


def bcc_interstitial_sites(base: Atoms, lattice_constant: float) -> dict[str, np.ndarray]:
    """Return the octahedral and tetrahedral sites of a perfect BCC cell.

    The cube axes are found from the second-neighbour bonds, so the cell may be
    in any orientation (here the rotated dislocation frame).
    """
    first_atom, vectors = neighbor_list("iD", base, 1.05 * lattice_constant)
    vectors = vectors[first_atom == 0]
    lengths = np.linalg.norm(vectors, axis=1)
    second = vectors[np.abs(lengths - lattice_constant) < 0.05 * lattice_constant]
    axes = [second[0] / lattice_constant]
    axes.append(next(v / lattice_constant for v in second if abs(np.dot(v, axes[0])) < 1e-3 * lattice_constant))
    axes.append(np.cross(axes[0], axes[1]))
    axes = np.array(axes)

    def unique_wrapped(points):
        frac = np.linalg.solve(base.cell.array.T, np.asarray(points).T).T
        frac = np.round(frac % 1.0, 4) % 1.0
        frac = np.unique(frac, axis=0)
        return frac @ base.cell.array

    octahedral, tetrahedral = [], []
    for position in base.positions:
        for i in range(3):
            for sign_i in (-1.0, 1.0):
                centre = position + sign_i * 0.5 * lattice_constant * axes[i]
                octahedral.append(centre)
                for j in range(3):
                    if j == i:
                        continue
                    for sign_j in (-1.0, 1.0):
                        tetrahedral.append(centre + sign_j * 0.25 * lattice_constant * axes[j])
    return {"octahedral": unique_wrapped(octahedral), "tetrahedral": unique_wrapped(tetrahedral)}


def map_to_dislocated(points: np.ndarray, base: Atoms, dislocated: Atoms) -> np.ndarray:
    """Move base-cell points into the dislocated cell with their neighbours' displacement."""
    points = np.atleast_2d(points)
    displacement, _ = find_mic(dislocated.positions - base.positions, dislocated.cell, dislocated.pbc)
    mapped = []
    for point in points:
        vectors, distances = find_mic(base.positions - point, base.cell, base.pbc)
        neighbours = distances <= 1.15 * distances.min() + 1e-6
        mapped.append(point + displacement[neighbours].mean(axis=0))
    return np.array(mapped)


class SoluteDislocationInteraction(CalculatorWorkflow):
    """Interaction energies of solutes with a 1/2<111> screw dislocation dipole.

    Args:
        host: BCC host element, e.g. ``"W"``.
        calculator: ASE calculator. Alternatively give ``model_name``.
        model_name, model_parameters, device: Passed to ``load_model``.
        lattice_constant: Host lattice constant in Angstrom; fitted with a
            Birch--Murnaghan EOS when omitted (``initial_lattice_constant`` is
            the starting guess).
        elastic_constants: 6x6 matrix in GPa; calculated when omitted.
        sizemults: In-plane size of the dipole cell, passed to atomman.
        line_repeat: Default cell thickness along the line, in Burgers vectors.
        fmax, optimizer, steps: Fixed-cell relaxation settings.
        pre_optimizer, pre_fmax: Optional first relaxation stage, e.g.
            ``"FIRE"`` to ``0.01`` eV/A before ``optimizer`` refines to ``fmax``.
        working_dir: Output folder for logs, structures and result tables.
        resume: Reuse rows of an existing ``interaction_results.csv`` in
            ``working_dir`` instead of recalculating them, so an interrupted
            map continues where it stopped.
    """

    def __init__(
        self,
        host: str,
        *,
        calculator=None,
        model_name: str | None = None,
        model_parameters: dict | None = None,
        device: str = "cuda",
        lattice_constant: float | None = None,
        initial_lattice_constant: float | None = None,
        elastic_constants=None,
        sizemults: Sequence[float] = (5, 4.5),
        line_repeat: int = 1,
        fmax: float = 0.01,
        optimizer: str = "BFGS",
        steps: int | None = None,
        working_dir: str | Path = ".",
        resume: bool = True,
        pre_optimizer: str | None = None,
        pre_fmax: float = 0.01,
    ) -> None:
        self.host = host
        self.properties = BasicProperties(
            model_name=model_name,
            model_parameters=model_parameters,
            device=device,
            calculator=calculator,
            working_dir=working_dir,
        )
        self.calculator = self.properties.get_calculator()
        self.init_working_dir(working_dir, "interaction")
        self._a0 = lattice_constant
        self._initial_a0 = initial_lattice_constant
        self._cij = None if elastic_constants is None else np.asarray(elastic_constants, dtype=float)
        if len(sizemults) != 2:
            raise ValueError("sizemults gives the two in-plane multipliers; use line_repeat for the thickness.")
        self.sizemults = tuple(float(value) for value in sizemults)
        self.line_repeat = int(line_repeat)
        self.fmax = fmax
        self.optimizer = optimizer
        self.steps = steps
        self.pre_optimizer = pre_optimizer
        self.pre_fmax = pre_fmax
        self._cells: dict[tuple[int, int], dict] = {}
        self._bulk_insertion: dict[tuple, float] = {}
        self.records: list[dict] = []
        results_file = Path(self.path("interaction_results.csv"))
        if resume and results_file.is_file() and results_file.stat().st_size > 0:
            self.records = pd.read_csv(results_file, keep_default_na=False).to_dict("records")

    # ------------------------------------------------------------------ host
    @property
    def lattice_constant(self) -> float:
        """Host lattice constant in Angstrom (fitted on first use)."""
        if self._a0 is None:
            guess = self._initial_a0 or bulk(self.host, "bcc", cubic=True).cell[0, 0]
            atoms = bulk(self.host, "bcc", a=guess, cubic=True)
            _, _, self._a0 = self.properties.calculate_equilibrium_a0_birch_murnaghan(atoms)
        return float(self._a0)

    @property
    def elastic_constants(self) -> np.ndarray:
        """Host elastic constants in GPa (calculated on first use)."""
        if self._cij is None:
            atoms = bulk(self.host, "bcc", a=self.lattice_constant, cubic=True)
            self._cij = self.properties.calculate_elastic_constants(atoms, verbose=False)
        return self._cij

    @property
    def burgers(self) -> float:
        return float(np.sqrt(3.0) / 2.0 * self.lattice_constant)

    @property
    def valley_spacing(self) -> float:
        """Distance a between neighbouring Peierls valleys, a0*sqrt(6)/3."""
        return float(np.sqrt(6.0) / 3.0 * self.lattice_constant)

    def _relax(self, atoms: Atoms, logfile: str) -> tuple[Atoms, float, float]:
        if self.pre_optimizer is not None:
            relax(atoms, self.calculator, optimizer=self.pre_optimizer, fmax=self.pre_fmax,
                  steps=self.steps, logfile=self.path(f"{Path(logfile).stem}_pre.log"))
        relaxed = relax(atoms, self.calculator, optimizer=self.optimizer, fmax=self.fmax,
                        steps=self.steps, logfile=self.path(logfile))
        energy = float(relaxed.get_potential_energy())
        max_force = float(np.linalg.norm(relaxed.get_forces(), axis=1).max(initial=0.0))
        return relaxed, energy, max_force

    # ------------------------------------------------------------------ cells
    def prepare(self, line_repeat: int | None = None, valley: int = 0) -> dict:
        """Build and relax the dipole cell for one thickness (cached).

        Args:
            line_repeat: Cell thickness along the line, in b.
            valley: Shift of the dipole centre along x, in Peierls valleys
                ``a``. Both cores move by ``valley * a``; the cell, the base
                lattice and the atom order are identical for every valley.

        Returns:
            dict: ``base`` and ``dislocation`` structures, their energies and the
            located ``cores``.
        """
        line_repeat = self.line_repeat if line_repeat is None else int(line_repeat)
        if line_repeat < 1:
            raise ValueError("line_repeat must be a positive integer.")
        key = (line_repeat, int(valley))
        if key in self._cells:
            return self._cells[key]

        screw = BCCScrewDislocation(self.host, self.lattice_constant, self.elastic_constants,
                                    self.calculator, working_dir=self.working_dir)
        dislocation = screw.create_dislocation_object()
        base_system, relaxed_system = screw.relax_dislocation_dipole(
            dislocation,
            disloc_center=(valley * self.valley_spacing, 0.0, 0.0),
            fmax=self.fmax,
            optimizer=self.optimizer,
            steps=self.steps,
            sizemults=(*self.sizemults, line_repeat),
            logfile=f"dipole_{line_repeat}b_v{valley}_relax.log" if valley else f"dipole_{line_repeat}b_relax.log",
        )
        base = base_system.dump("ase_Atoms")
        relaxed = relaxed_system.dump("ase_Atoms")
        base.calc = self.calculator
        relaxed.calc = self.calculator
        cores = locate_screw_cores(base, relaxed, self.burgers)
        if len(cores) != 2 or {core.sign for core in cores} != {-1, 1}:
            raise RuntimeError(f"Expected two cores of opposite sign, found {len(cores)}.")
        cell = {
            "line_repeat": line_repeat,
            "valley": int(valley),
            "base": base,
            "dislocation": relaxed,
            "e_base": float(base.get_potential_energy()),
            "e_dislocation": float(relaxed.get_potential_energy()),
            "cores": cores,
        }
        suffix = f"_v{valley}" if valley else ""
        relaxed.write(self.path(f"{self.host}_dipole_{line_repeat}b{suffix}.extxyz"))
        self._cells[key] = cell
        return cell

    def check_core(self, cell: dict, relaxed: Atoms) -> dict:
        """Re-locate the cores after a solute relaxation and compare with ``cell``.

        Only the first ``len(base)`` atoms are used, so appended interstitials
        are ignored. ``core_ok`` is False when the two cores are not found
        again, or when the positive core moved by more than ``0.25 a``
        (``a`` the Peierls-valley spacing), i.e. left its column triangle.
        """
        base = cell["base"]
        found = locate_screw_cores(base, relaxed[: len(base)], self.burgers)
        plus = cell["cores"][0]
        if not found or found[0].sign != plus.sign:
            return {"core_shift_A": float("nan"), "core_ok": False}
        shift = float(np.linalg.norm(_in_plane_offsets(found[0].center, plus.center, base.cell.array)[0]))
        ok = len(found) == 2 and {core.sign for core in found} == {-1, 1} and shift <= 0.25 * self.valley_spacing
        return {"core_shift_A": shift, "core_ok": bool(ok)}

    # ------------------------------------------------------------------ sites
    def _core_site_position(self, cell: dict, core: ScrewCore, offset: Sequence[float]) -> np.ndarray:
        """Base-frame Cartesian position of a core-frame offset ``(dx/a0, dy/a0, dz/b)``."""
        dx, dy, dz = offset
        xy = core.center + core.frame_offset(np.array([dx, dy]) * self.lattice_constant)
        z = cell["base"].positions[core.lone_vertex_atom, 2] + dz * self.burgers
        return np.array([xy[0], xy[1], z])

    def substitutional_sites(self, r_cut: float | None = 10.0, *, line_repeat: int | None = None,
                             symmetry: bool = True, shells: int | None = None,
                             min_core2_ratio: float | None = None) -> pd.DataFrame:
        """List host columns around the positive core within ``r_cut`` (Angstrom).

        One atom (the lowest along the line) is taken per <111> column. With
        ``symmetry``, columns related by the 3-fold axis of the core are merged
        and counted in ``multiplicity``; ``members`` lists the atom ids of all
        merged columns. ``partner_atom`` is the equivalent atom at the
        negative core.

        Args:
            r_cut: Cutoff radius in Angstrom. Ignored when ``shells`` is given.
            shells: Keep the first ``shells`` column shells (distinct radii)
                instead of a radius cutoff.
            min_core2_ratio: When given, drop columns closer to the negative
                core than ``min_core2_ratio * r_cut`` (the effective cutoff).
        """
        cell = self.prepare(line_repeat)
        base = cell["base"]
        plus, minus = cell["cores"]
        representatives, _ = _columns(base)
        offsets = _in_plane_offsets(base.positions[representatives], plus.center, base.cell.array)
        radius = np.linalg.norm(offsets, axis=1)
        shell_radii = np.unique(np.round(radius, 2))
        shell_of = np.searchsorted(shell_radii, np.round(radius, 2)) + 1
        if shells is not None:
            # Halfway to the next shell, so rounding cannot drop the last one.
            r_cut = float(np.mean(shell_radii[shells - 1:shells + 1]))
        if r_cut is None:
            raise ValueError("Give r_cut or shells.")
        core2_distance = np.linalg.norm(
            _in_plane_offsets(base.positions[representatives], minus.center, base.cell.array), axis=1)
        # Within a shell, start from the direction of the core's lone-vertex
        # column so the kept representative is reproducible.
        lone = _in_plane_offsets(base.positions[plus.lone_vertex_atom], plus.center, base.cell.array)[0]
        angle = np.abs(np.angle(np.exp(1j * (np.arctan2(offsets[:, 1], offsets[:, 0])
                                             - np.arctan2(lone[1], lone[0])))))
        order = np.lexsort((angle, np.round(radius, 3)))
        minus_offsets = _in_plane_offsets(base.positions[representatives], minus.center, base.cell.array)

        rotations = [np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                     for t in (2 * np.pi / 3, 4 * np.pi / 3)]
        rows: list[dict] = []
        excluded = 0
        for index in order:
            if radius[index] > r_cut:
                break
            if min_core2_ratio is not None and core2_distance[index] < min_core2_ratio * r_cut:
                excluded += 1
                continue
            offset = offsets[index]
            if symmetry:
                images = [rotation @ offset for rotation in rotations]
                match = next((row for row in rows
                              if any(np.linalg.norm(image - row["_offset"]) < 0.2 for image in images)), None)
                if match is not None:
                    match["multiplicity"] += 1
                    match["members"] += f",{int(representatives[index])}"
                    continue
            mirrored = minus.frame_offset(offset)
            partner = representatives[int(np.argmin(np.linalg.norm(minus_offsets - mirrored, axis=1)))]
            rows.append({
                "atom_id": int(representatives[index]),
                "partner_atom": int(partner),
                "dx_A": float(offset[0]),
                "dy_A": float(offset[1]),
                "r_A": float(radius[index]),
                "theta_deg": float(np.degrees(np.arctan2(offset[1], offset[0]))),
                "shell": int(shell_of[index]),
                "r_core2_A": float(core2_distance[index]),
                "multiplicity": 1,
                "members": str(int(representatives[index])),
                "_offset": offset,
            })
        if excluded:
            logger.warning("Excluded %d columns closer than %.1f A to the second core.",
                           excluded, min_core2_ratio * r_cut)
        return pd.DataFrame(rows).drop(columns="_offset")

    def interstitial_sites(self, r_cut: float = 6.0, *, kinds: Iterable[str] = ("octahedral", "tetrahedral"),
                           line_repeat: int | None = None) -> pd.DataFrame:
        """List perfect-lattice O/T sites within ``r_cut`` of the positive core.

        Positions are given both in the base cell and mapped into the relaxed
        dislocation cell; only sites in the first Burgers vector along the line
        are kept (the others are translations of them).
        """
        cell = self.prepare(line_repeat)
        base, dislocated = cell["base"], cell["dislocation"]
        plus = cell["cores"][0]
        all_sites = bcc_interstitial_sites(base, self.lattice_constant)
        z0 = base.positions[:, 2].min()
        rows = []
        for kind in kinds:
            sites = all_sites[kind]
            sites = sites[(sites[:, 2] - z0) < self.burgers - 1e-3]
            offsets = _in_plane_offsets(sites, plus.center, base.cell.array)
            radius = np.linalg.norm(offsets, axis=1)
            keep = radius <= r_cut
            mapped = map_to_dislocated(sites[keep], base, dislocated)
            for site, moved, offset, r in zip(sites[keep], mapped, offsets[keep], radius[keep], strict=True):
                rows.append({"kind": kind, "x_base_A": site[0], "y_base_A": site[1], "z_base_A": site[2],
                             "x_A": moved[0], "y_A": moved[1], "z_A": moved[2],
                             "dx_A": offset[0], "dy_A": offset[1], "r_A": r})
        return pd.DataFrame(rows).sort_values(["r_A", "kind"]).reset_index(drop=True)

    # ------------------------------------------------------------------ references
    def bulk_insertion_energy(self, solute: str, site: str = "octahedral",
                              supercell: Sequence[int] = (5, 5, 5)) -> float:
        """Energy to insert one interstitial into perfect bulk at an O or T site (cached)."""
        key = (solute, site, tuple(supercell))
        if key not in self._bulk_insertion:
            local = {"octahedral": (0.5, 0.0, 0.0), "tetrahedral": (0.5, 0.25, 0.0)}[site]
            host = bulk(self.host, "bcc", a=self.lattice_constant, cubic=True).repeat(tuple(supercell))
            host.calc = self.calculator
            e_host = float(host.get_potential_energy())
            centre = (np.asarray(supercell) // 2 + np.asarray(local)) * self.lattice_constant
            with_solute = host.copy()
            with_solute.append(Atom(solute, centre))
            _, e_solute, _ = self._relax(with_solute, f"bulk_{solute}_{site}.log")
            self._bulk_insertion[key] = e_solute - e_host
        return self._bulk_insertion[key]

    # ------------------------------------------------------------------ calculations
    def _previous(self, **key) -> dict | None:
        """Return an earlier record matching all ``key`` values (for resuming)."""
        for record in self.records:
            if all(str(record.get(name)) == str(value) for name, value in key.items()):
                return record
        return None

    def _record(self, kind: str, solute: str, label: str, cycle: EnergyCycle, cell: dict,
                relaxed: Atoms, max_force: float, structure_file: Path, extra: dict) -> dict:
        record = {
            "host": self.host,
            "kind": kind,
            "solute": solute,
            "site": label,
            "line_repeat": cell["line_repeat"],
            **asdict(cycle),
            "E_int_eV_per_solute": cycle.interaction_energy,
            "max_force_eVA": max_force,
            "converged": max_force <= self.fmax,
            "structure_file": str(structure_file),
            **extra,
        }
        self.records.append(record)
        self.save_results()
        return record

    def substitutional(self, solute: str, atom_ids: Sequence[int], *, line_repeat: int | None = None,
                       label: str | None = None, valley: int = 0) -> dict:
        """Interaction energy of solutes replacing ``atom_ids`` (0-based) in the dipole cell.

        ``valley`` selects the dipole shifted by ``valley`` Peierls valleys
        (see ``prepare``); the atom ids refer to the same lattice sites.
        Each record carries ``core_shift_A`` and ``core_ok`` from
        ``check_core``; failed sites are kept and flagged, never dropped.
        """
        cell = self.prepare(line_repeat, valley)
        atom_ids = np.atleast_1d(np.asarray(atom_ids, dtype=int))
        if len(atom_ids) == 0 or len(np.unique(atom_ids)) != len(atom_ids):
            raise ValueError("atom_ids must contain unique 0-based indices.")
        if np.any(atom_ids < 0) or np.any(atom_ids >= len(cell["base"])):
            raise IndexError(f"atom_ids must be in [0, {len(cell['base'])}).")
        label = label or "-".join(map(str, atom_ids))
        valley_key = {"valley": valley} if valley else {}
        tag = f"sub_{solute}_{label}_{cell['line_repeat']}b" + (f"_v{valley}" if valley else "")
        previous = self._previous(kind="substitutional", solute=solute, line_repeat=cell["line_repeat"],
                                  atom_ids=",".join(map(str, atom_ids)), **valley_key)
        if previous is not None:
            return previous

        if solute == self.host:
            cycle = EnergyCycle(cell["e_dislocation"], cell["e_dislocation"], cell["e_base"], cell["e_base"],
                                len(atom_ids))
            return self._record("substitutional", solute, label, cycle, cell, cell["dislocation"], 0.0,
                                Path(""), {"atom_ids": ",".join(map(str, atom_ids)), **valley_key,
                                           "core_shift_A": 0.0, "core_ok": True})

        reference = cell["base"].copy()
        dislocated = cell["dislocation"].copy()
        for atom_id in atom_ids:
            reference[atom_id].symbol = solute
            dislocated[atom_id].symbol = solute
        _, e_reference_solute, _ = self._relax(reference, f"{tag}_reference.log")
        relaxed, e_dislocation_solute, max_force = self._relax(dislocated, f"{tag}_dislocation.log")
        structure_file = Path(self.path(f"{tag}.extxyz"))
        relaxed.write(structure_file)
        cycle = EnergyCycle(cell["e_dislocation"], e_dislocation_solute, cell["e_base"], e_reference_solute,
                            len(atom_ids))
        offsets = _in_plane_offsets(cell["base"].positions[atom_ids], cell["cores"][0].center,
                                    cell["base"].cell.array)
        core = self.check_core(cell, relaxed)
        if not core["core_ok"]:
            logger.warning("%s: core moved by %.2f A or changed structure.", tag, core["core_shift_A"])
        return self._record("substitutional", solute, label, cycle, cell, relaxed, max_force, structure_file,
                            {"atom_ids": ",".join(map(str, atom_ids)), **valley_key,
                             "r_A": float(np.linalg.norm(offsets[0])), **core})

    def substitutional_map(self, solute: str, r_cut: float | None = 10.0, *, symmetry: bool = True,
                           n_per_core: int = 1, line_repeat: int | None = None, shells: int | None = None,
                           min_core2_ratio: float | None = None) -> pd.DataFrame:
        """Interaction energy of ``solute`` on every column within ``r_cut`` of the core.

        ``n_per_core=1`` places one solute next to the positive core;
        ``n_per_core=2`` also fills the equivalent site at the negative core.
        ``shells`` and ``min_core2_ratio`` are passed to ``substitutional_sites``.
        """
        if n_per_core not in (1, 2):
            raise ValueError("n_per_core must be 1 or 2.")
        sites = self.substitutional_sites(r_cut, line_repeat=line_repeat, symmetry=symmetry, shells=shells,
                                          min_core2_ratio=min_core2_ratio)
        rows = []
        for site in sites.itertuples():
            ids = [site.atom_id] if n_per_core == 1 else [site.atom_id, site.partner_atom]
            result = self.substitutional(solute, ids, line_repeat=line_repeat, label=f"r{site.r_A:.2f}_{site.atom_id}")
            rows.append({**site._asdict(), **result})
        frame = pd.DataFrame(rows).drop(columns="Index")
        frame.to_csv(self.path(f"{self.host}_{solute}_substitutional_map.csv"), index=False)
        return frame

    def _interstitial_reference(self, solute: str, positions: np.ndarray, cell: dict, reference: str) -> tuple:
        """Return (E_ref, E_ref+solutes) for ``len(positions)`` interstitials."""
        n = len(positions)
        if reference == "bulk_octahedral":
            return 0.0, n * self.bulk_insertion_energy(solute, "octahedral")
        if reference == "same_cell":
            base = cell["base"]
            octahedral = bcc_interstitial_sites(base, self.lattice_constant)["octahedral"]
            with_solute = base.copy()
            for position in positions:
                _, distances = find_mic(octahedral - position, base.cell, base.pbc)
                with_solute.append(Atom(solute, octahedral[int(np.argmin(distances))]))
            _, energy, _ = self._relax(with_solute, f"same_cell_{solute}_{n}_{cell['line_repeat']}b.log")
            return cell["e_base"], energy
        raise ValueError(f"reference must be one of {INTERSTITIAL_REFERENCES}.")

    def interstitial(self, solute: str, *, site: str | Sequence[float] | None = None,
                     positions: np.ndarray | None = None, n_per_core: int = 2,
                     reference: str = "bulk_octahedral", line_repeat: int | None = None,
                     label: str | None = None) -> dict:
        """Interaction energy of interstitial solutes near the cores.

        Args:
            solute: Interstitial species, e.g. ``"C"``.
            site: A ``CORE_SITES`` name or a core-frame offset ``(dx/a0, dy/a0, dz/b)``.
                The solute is placed at the equivalent site of ``n_per_core``
                cores (positive core first).
            positions: Explicit Cartesian positions in the dislocation cell,
                instead of ``site``.
            reference: ``"bulk_octahedral"`` (default) or ``"same_cell"``.
        """
        if reference not in INTERSTITIAL_REFERENCES:
            raise ValueError(f"reference must be one of {INTERSTITIAL_REFERENCES}.")
        cell = self.prepare(line_repeat)
        if (site is None) == (positions is None):
            raise ValueError("Give either site or positions.")
        if positions is None:
            offset = CORE_SITES[site] if isinstance(site, str) else tuple(site)
            if n_per_core not in (1, 2):
                raise ValueError("n_per_core must be 1 or 2.")
            base_positions = np.array([self._core_site_position(cell, core, offset)
                                       for core in cell["cores"][:n_per_core]])
            positions = map_to_dislocated(base_positions, cell["base"], cell["dislocation"])
            label = label or (site if isinstance(site, str) else "custom")
        positions = np.atleast_2d(np.asarray(positions, dtype=float))
        label = label or "xyz_" + "_".join(f"{value:.2f}" for value in positions.ravel())
        tag = f"int_{solute}_{label}_{len(positions)}x_{cell['line_repeat']}b_{reference}"
        previous = self._previous(kind="interstitial", solute=solute, site=label, n_solutes=len(positions),
                                  line_repeat=cell["line_repeat"], reference=reference)
        if previous is not None:
            return previous

        dislocated = cell["dislocation"].copy()
        for position in positions:
            dislocated.append(Atom(solute, position))
        relaxed, e_dislocation_solute, max_force = self._relax(dislocated, f"{tag}.log")
        structure_file = Path(self.path(f"{tag}.extxyz"))
        relaxed.write(structure_file)
        e_reference, e_reference_solute = self._interstitial_reference(solute, positions, cell, reference)
        cycle = EnergyCycle(cell["e_dislocation"], e_dislocation_solute, e_reference, e_reference_solute,
                            len(positions))
        return self._record("interstitial", solute, label, cycle, cell, relaxed, max_force, structure_file,
                            {"reference": reference, **self._describe_interstitials(cell, positions, relaxed),
                             **self.check_core(cell, relaxed)})

    def _describe_interstitials(self, cell: dict, initial: np.ndarray, relaxed: Atoms) -> dict:
        """Initial and final distance to the nearest core and final coordination of the first solute."""
        n = len(initial)
        final = relaxed.positions[-n:]
        cores = cell["cores"]

        def nearest_core(point):
            return min(float(np.linalg.norm(_in_plane_offsets(point, core.center, relaxed.cell.array)[0]))
                       for core in cores)

        host_part = relaxed[:-n]
        vectors, distances = find_mic(host_part.positions - final[0], relaxed.cell, relaxed.pbc)
        return {
            "x_A": float(final[0, 0]), "y_A": float(final[0, 1]), "z_A": float(final[0, 2]),
            "r_initial_A": nearest_core(initial[0]),
            "r_final_A": nearest_core(final[0]),
            "nearest_host_A": float(distances.min()),
            "coordination": int(np.sum(distances <= 0.6 * self.lattice_constant)),
        }

    def interstitial_map(self, solute: str, r_cut: float = 6.0, *,
                         kinds: Iterable[str] = ("octahedral", "tetrahedral"),
                         reference: str = "bulk_octahedral", line_repeat: int | None = None,
                         merge_tolerance: float = 0.3) -> pd.DataFrame:
        """Relax ``solute`` from every O/T site within ``r_cut`` of the positive core.

        Starting sites that relax into the same final position (within
        ``merge_tolerance`` Angstrom) share a ``final_site`` number.
        """
        sites = self.interstitial_sites(r_cut, kinds=kinds, line_repeat=line_repeat)
        rows = []
        for number, site in enumerate(sites.itertuples()):
            result = self.interstitial(solute, positions=[[site.x_A, site.y_A, site.z_A]],
                                       reference=reference, line_repeat=line_repeat,
                                       label=f"{site.kind[0]}{number}")
            rows.append({"start_kind": site.kind, "start_r_A": site.r_A, **result})
        frame = pd.DataFrame(rows)
        cell_array = self.prepare(line_repeat)["dislocation"].cell
        finals = frame[["x_A", "y_A", "z_A"]].to_numpy()
        labels = -np.ones(len(frame), dtype=int)
        for i in range(len(frame)):
            if labels[i] >= 0:
                continue
            labels[i] = labels.max() + 1
            _, distances = find_mic(finals - finals[i], cell_array, True)
            labels[(distances < merge_tolerance) & (labels < 0)] = labels[i]
        frame["final_site"] = labels
        frame.to_csv(self.path(f"{self.host}_{solute}_interstitial_map.csv"), index=False)
        return frame

    def scan_line_length(self, solute: str, line_repeats: Iterable[int] = range(1, 11), *,
                         site: str | Sequence[float] = "P", n_per_core: int = 2,
                         reference: str = "bulk_octahedral") -> pd.DataFrame:
        """Interstitial interaction energy versus cell thickness h = line_repeat * b."""
        rows = []
        for line_repeat in line_repeats:
            result = self.interstitial(solute, site=site, n_per_core=n_per_core, reference=reference,
                                       line_repeat=line_repeat)
            rows.append({**result, "x_line": 1.0 / line_repeat})
        frame = pd.DataFrame(rows)
        frame.to_csv(self.path(f"{self.host}_{solute}_line_length_scan.csv"), index=False)
        return frame

    def core_pair_interaction(self, solute: str, site: str | Sequence[float] = "O5",
                              reference: str = "bulk_octahedral") -> float:
        """Solute--solute interaction along the core: E_int(h = 1b) - E_int(h = 2b)."""
        e1 = self.interstitial(solute, site=site, line_repeat=1, reference=reference)["E_int_eV_per_solute"]
        e2 = self.interstitial(solute, site=site, line_repeat=2, reference=reference)["E_int_eV_per_solute"]
        return e1 - e2

    # ------------------------------------------------------------------ output
    def results(self) -> pd.DataFrame:
        """All calculations of this workflow, one row each."""
        return pd.DataFrame.from_records(self.records)

    def save_results(self, filename: str = "interaction_results.csv") -> Path:
        """Write ``results()`` to ``working_dir`` (called after every calculation)."""
        path = Path(self.path(filename))
        self.results().to_csv(path, index=False)
        return path


def load_line_concentration_reference(host: str = "W", solute: str = "C") -> pd.DataFrame:
    """Return packaged interaction energies versus line concentration, if available."""
    path = reference_path("interaction", f"{host}_{solute}_line_concentration.csv")
    if path is None:
        raise KeyError(f"No line-concentration reference data for {host}-{solute}.")
    return pd.read_csv(path)


def plot_interaction_map(frame: pd.DataFrame, filename: str | Path | None = None, *, title: str = ""):
    """Plot E_int at each site in the plane normal to the line and versus distance.

    ``frame`` is the output of ``substitutional_map`` (needs ``dx_A``, ``dy_A``,
    ``r_A`` and ``E_int_eV_per_solute``). Symmetry-equivalent sites are drawn
    by rotating each site by 120 and 240 degrees about the core.
    """
    fig, (ax_map, ax_r) = plt.subplots(1, 2, figsize=(9, 4))
    energies = frame["E_int_eV_per_solute"].to_numpy()
    xy = frame[["dx_A", "dy_A"]].to_numpy()
    for angle in (0.0, 2 * np.pi / 3, 4 * np.pi / 3):
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = xy @ rotation.T
        scatter = ax_map.scatter(points[:, 0], points[:, 1], c=energies, cmap="coolwarm_r",
                                 vmin=-np.abs(energies).max(), vmax=np.abs(energies).max(), s=60)
    ax_map.plot(0, 0, "k+", markersize=12)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x (Å)")
    ax_map.set_ylabel("y (Å)")
    fig.colorbar(scatter, ax=ax_map, label="E_int (eV/solute)")
    ax_r.plot(frame["r_A"], energies, "o")
    ax_r.axhline(0.0, color="black", linewidth=0.8)
    ax_r.set_xlabel("Distance to core (Å)")
    ax_r.set_ylabel("E_int (eV/solute)")
    ax_r.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if filename is not None:
        fig.savefig(filename, dpi=300)
    return fig


def plot_line_length_scan(frame: pd.DataFrame, filename: str | Path | None = None, *, label: str = "Calculated",
                          reference: pd.DataFrame | None = None):
    """Plot E_int versus line concentration x = b/h, with optional reference data."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ordered = frame.sort_values("x_line")
    ax.plot(ordered["x_line"], ordered["E_int_eV_per_solute"], "ks-", label=label)
    if reference is not None:
        for source, rows in reference.groupby("source", sort=False):
            style = "-" if rows["h_over_b"].isna().all() else "o"
            ax.plot(rows["x_line"], rows["E_int_eV_per_solute"], style, label=source)
    ax.set_xlabel("x = b/h")
    ax.set_ylabel("E_int (eV/solute)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    if filename is not None:
        fig.savefig(filename, dpi=300)
    return fig
