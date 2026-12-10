"""Single straight dislocations (monopoles) of any character.

The monopole set-up follows La Rosa et al., Acta Mater. 301 (2025) 121561,
Appendix A.2: a cylinder of mobile atoms around one straight dislocation,
surrounded by a shell of atoms held at the anisotropic Volterra displacement
field. The cell is periodic along the line and open in the two other
directions. Edge, screw and mixed dislocations use the same builder, and a
dislocation that can split is built as two partials at a chosen spacing.

Axes of the built cell: x is the glide direction, y the slip-plane normal and
z the dislocation line (the paper puts the line along X and the normal along Z).
"""

from __future__ import annotations

import warnings
from copy import deepcopy

import atomman as am
import atomman.unitconvert as uc
import matplotlib.pyplot as plt
import numpy as np
from ase.calculators.calculator import PropertyNotImplementedError
from ase.constraints import FixAtoms

from atomdefectkit.materials import (
    LA_ROSA_2025_MOBILE_RADIUS_NM,
    LA_ROSA_2025_MONOPOLE_CELLS,
    DislocationGeometry,
    Material,
    resolve_material,
)
from atomdefectkit.plotting import atomman_cmap_compat
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow

#: Mobile radius and fixed-shell width (Angstrom) for quick test runs.
QUICK_RADIUS = 40.0
QUICK_BOUNDARY_WIDTH = 10.0

# Deprecated names: "prototype" also means a crystal prototype in this package.
PROTOTYPE_RADIUS = QUICK_RADIUS
PROTOTYPE_BOUNDARY_WIDTH = QUICK_BOUNDARY_WIDTH


@renamed_kwargs(prototype="quick")
def la_rosa_2025_cell(material_id: str, geometry_name: str, quick: bool = False) -> dict:
    """Return the monopole cell of La Rosa et al. 2025 (Table A.7) as builder keyword arguments.

    The cell is square in the paper, so the mobile radius is 28 nm and the
    fixed shell fills the rest of the half-width of the smaller side (about
    0.5 M atoms). ``quick=True`` keeps the paper's line length but uses
    :data:`QUICK_RADIUS` and :data:`QUICK_BOUNDARY_WIDTH` (about 10-25 k atoms).

    Returns:
        dict: ``line_length``, ``radius`` and ``boundary_width`` in Angstrom.

    Raises:
        KeyError: If the paper has no cell for this material and geometry.
    """
    try:
        line_nm, glide_nm, normal_nm = LA_ROSA_2025_MONOPOLE_CELLS[material_id][geometry_name]
    except KeyError:
        known = ", ".join(sorted(LA_ROSA_2025_MONOPOLE_CELLS))
        raise KeyError(f"No La Rosa 2025 cell for {material_id!r} / {geometry_name!r}. Materials: {known}.") from None
    if quick:
        return {"line_length": 10.0 * line_nm, "radius": QUICK_RADIUS, "boundary_width": QUICK_BOUNDARY_WIDTH}
    radius = 10.0 * LA_ROSA_2025_MOBILE_RADIUS_NM
    half_width = 10.0 * min(glide_nm, normal_nm) / 2.0
    return {"line_length": 10.0 * line_nm, "radius": radius, "boundary_width": half_width - radius}


class DislocationMonopole(CalculatorWorkflow):
    """Build, relax and analyse one straight dislocation in a cylindrical cell.

    Args:
        material: :class:`~atomdefectkit.materials.Material` or a registered id, e.g. ``"NiAl"``.
        lattice_constant: Relaxed lattice constant in Angstrom.
        elastic_constants: 6x6 elastic constants in GPa (Voigt notation), cubic.
        calculator: ASE-compatible calculator.
        geometry: A :class:`~atomdefectkit.materials.DislocationGeometry` or the
            name of one in ``material.prototype.dislocations``, e.g. ``"edge_-111_110"``.
        working_dir: Base output directory; outputs go to ``dislocation/<name>/`` below it.
    """

    @renamed_kwargs(elastic_constant="elastic_constants")
    def __init__(
        self,
        material: Material | str,
        lattice_constant: float,
        elastic_constants,
        calculator,
        geometry: DislocationGeometry | str,
        working_dir=".",
    ):
        self.material = resolve_material(material, initial_a0=lattice_constant)
        if isinstance(geometry, str):
            available = self.material.prototype.dislocations
            if geometry not in available:
                known = ", ".join(available) or "none"
                raise KeyError(
                    f"The {self.material.structure} prototype has no dislocation {geometry!r}. Available: {known}."
                )
            geometry = available[geometry]
        if not isinstance(geometry, DislocationGeometry):
            raise TypeError(f"geometry must be a DislocationGeometry or a name, got {type(geometry).__name__}.")
        self.geometry = geometry
        self.a0 = float(lattice_constant)
        self.cij = np.array(elastic_constants, dtype=float, copy=True)
        self.calculator = calculator
        self.base_system = None
        self.disl_system = None
        self.structure = None
        self.relaxed_structure = None
        self.core_positions = None
        self.line_period = None
        self.init_working_dir(working_dir, "dislocation", geometry.name or "dislocation")

    def _elastic_constants(self):
        if self.material.prototype.elastic_symmetry != "cubic":
            raise NotImplementedError("Dislocation monopoles are only set up for cubic elastic constants.")
        c11, c12, c44 = (float(self.cij[i, j]) for i, j in ((0, 0), (0, 1), (3, 3)))
        if (c11 - c12) <= 0.0 or (c11 + 2.0 * c12) <= 0.0 or c44 <= 0.0:
            raise ValueError(
                f"Elastic constants are mechanically unstable for cubic {self.material.structure.upper()} "
                f"(C11={c11:.6g}, C12={c12:.6g}, C44={c44:.6g} GPa)."
            )
        return am.ElasticConstants(
            C11=uc.set_in_units(c11, "GPa"), C12=uc.set_in_units(c12, "GPa"), C44=uc.set_in_units(c44, "GPa")
        )

    def create_dislocation_object(self, burgers=None):
        """Return the atomman dislocation for this geometry.

        Args:
            burgers: Burgers vector in lattice coordinates. Defaults to the full
                Burgers vector; pass ``geometry.partial_burgers`` for one partial.
        """
        geometry = self.geometry
        unit_cell = am.load("ase_Atoms", self.material.build(self.a0))
        return am.defect.Dislocation(
            unit_cell,
            self._elastic_constants(),
            np.array(geometry.burgers if burgers is None else burgers, dtype=float),
            np.array(geometry.line_direction, dtype=float),
            np.array(geometry.slip_plane, dtype=float),
            m="x",
            n="y",
            conventional_setting=geometry.conventional_setting,
            shift=np.array(geometry.shift),
            shiftscale=True,
        )

    def pre_log_factor(self) -> float:
        """Return the anisotropic pre-logarithmic energy factor E(beta) = K|b|^2/4pi in eV/Angstrom."""
        dislocation = self.create_dislocation_object()
        return float(uc.get_in_units(dislocation.dislsol.preln, "eV/angstrom"))

    def build(
        self,
        radius: float,
        line_length: float | None = None,
        line_repeats: int | None = None,
        boundary_width: float = 10.0,
        partial_separation: float | None = None,
        center=(0.0, 0.0),
    ):
        """Build the unrelaxed monopole.

        Args:
            radius: Radius of the mobile cylinder in Angstrom.
            line_length: Target length along the line in Angstrom, rounded to
                whole line periods. Ignored when ``line_repeats`` is given.
            line_repeats: Number of line periods. Defaults to 1 if neither is given.
            boundary_width: Minimum thickness of the fixed shell in Angstrom. It
                should exceed the calculator cut-off.
            partial_separation: Build two partials this far apart (Angstrom),
                rounded to whole ``glide_period`` steps. ``None`` builds the
                undissociated (Volterra) dislocation.
            center: In-plane ``(x, y)`` offset of the core in Angstrom from the
                default core site. Try several to find the lowest-energy core.

        Returns:
            ase.Atoms: The monopole, with the shell fixed by ``FixAtoms``.
        """
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be a positive finite number.")
        if not np.isfinite(boundary_width) or boundary_width <= 0.0:
            raise ValueError("boundary_width must be a positive finite number.")
        dislocation = self.create_dislocation_object()
        line_period = float(dislocation.rcell.box.c)
        self.line_period = line_period
        if line_repeats is None:
            line_repeats = 1 if line_length is None else max(1, int(round(line_length / line_period)))
        if int(line_repeats) < 1:
            raise ValueError("line_repeats must be a positive integer.")
        center = np.array([center[0], center[1], 0.0], dtype=float)
        width = 2.0 * (radius + boundary_width)

        if partial_separation is None:
            base_system, disl_system = dislocation.monopole(
                sizemults=[2, 2, int(line_repeats)],
                amin=width,
                bmin=width,
                center=center,
                boundaryshape="cylinder",
                boundarywidth=boundary_width,
                return_base_system=True,
            )
            core_positions = [center]
        else:
            if not self.geometry.can_dissociate:
                raise ValueError(f"{self.geometry.name or 'This dislocation'} has no partial Burgers vector.")
            base_system, disl_system, core_positions = self._build_dissociated(
                dislocation, int(line_repeats), width, boundary_width, partial_separation, center
            )

        # The ASE dump moves the box origin to zero; report cores in that frame.
        atoms = disl_system.dump("ase_Atoms")
        origin = np.asarray(disl_system.box.origin, dtype=float)
        core_positions = [np.asarray(core, dtype=float) - origin for core in core_positions]
        fixed = disl_system.atoms.atype > base_system.natypes
        atoms.set_constraint(FixAtoms(mask=fixed))
        atoms.info.update(
            {
                "dislocation": self.geometry.name,
                "character": self.geometry.character,
                "burgers_lattice": list(self.geometry.burgers),
                "line_direction_lattice": list(self.geometry.line_direction),
                "slip_plane": list(self.geometry.slip_plane),
                "lattice_constant": self.a0,
                "mobile_radius_A": float(radius),
                "n_fixed": int(fixed.sum()),
                "core_positions_A": [list(map(float, c[:2])) for c in core_positions],
            }
        )
        self.base_system = base_system
        self.disl_system = disl_system
        self.core_positions = np.array(core_positions)
        self.structure = atoms
        return atoms

    def _build_dissociated(self, dislocation, line_repeats, width, boundary_width, separation, center):
        step = self.geometry.glide_distance(self.a0)
        n_steps = int(round(float(separation) / step))
        if n_steps < 1:
            raise ValueError(f"partial_separation must be at least one glide period ({step:.3f} A).")
        # Both partials sit on equivalent core sites, n_steps glide periods apart.
        first = center - np.array([(n_steps // 2) * step, 0.0, 0.0])
        cores = [first, first + np.array([n_steps * step, 0.0, 0.0])]

        base_system, _ = dislocation.monopole(
            sizemults=[2, 2, line_repeats],
            amin=width,
            bmin=width,
            boundaryshape="cylinder",
            boundarywidth=boundary_width,
            return_base_system=True,
        )
        partial = self.create_dislocation_object(self.geometry.partial_burgers)
        disl_system = deepcopy(base_system)
        positions = base_system.atoms.pos
        displacement = sum(partial.dislsol.displacement(positions - core) for core in cores)
        disl_system.atoms.pos = positions + displacement
        disl_system.pbc = [False, False, True]
        disl_system.wrap()
        shape = dislocation.cylinder_boundary(base_system.box, boundary_width)
        disl_system.atoms.atype[shape.outside(disl_system.atoms.pos)] += base_system.natypes
        disl_system.symbols = 2 * base_system.symbols
        return base_system, disl_system, cores

    @renamed_kwargs(steps="max_steps")
    def relax(
        self,
        fmax: float = 0.01,
        optimizer: str = "FIRE",
        max_steps: int | None = None,
        relax_line_length: bool = False,
        logfile: str | None = None,
    ):
        """Relax the mobile atoms of the built monopole.

        Args:
            fmax: Force convergence threshold in eV/Angstrom.
            optimizer: ASE optimizer label.
            max_steps: Optional maximum number of optimizer steps.
            relax_line_length: Also relax the cell length along the line
                (zero sigma_zz), as in the paper.
            logfile: Optimizer log file name inside ``working_dir``.

        Returns:
            ase.Atoms: The relaxed structure (a copy of the built one).
        """
        if self.structure is None:
            raise RuntimeError("Call build() before relax().")
        atoms = self.structure.copy()
        optimizer_name = normalize_optimizer_name(optimizer)
        filter_kwargs = {}
        if relax_line_length:
            filter_kwargs = {"cell_filter": "frechet", "mask": [0, 0, 1, 0, 0, 0]}
        relax(
            atoms,
            self.calculator,
            optimizer=optimizer_name,
            fmax=fmax,
            steps=max_steps,
            logfile=self.path(logfile or f"{optimizer_name.lower()}_relax.log"),
            **filter_kwargs,
        )
        self.relaxed_structure = atoms
        return atoms

    def energy_profile(self, radii, structure=None) -> dict:
        """Return the excess energy per length inside cylinders of radius R (Eq. A.1 of the paper).

        E_atm(R) is the summed per-atom energy of atoms within R of the first
        core, minus the same sum in the perfect crystal. The calculator must
        provide per-atom energies. Subtract ``pre_log_factor * ln(R / r_core)``
        to get the core energy.

        Args:
            radii: Radii in Angstrom, smaller than the mobile radius.
            structure: Structure to evaluate. Defaults to the relaxed one.

        Returns:
            dict: ``radius`` (A), ``excess_energy_per_length`` (eV/A) and
            ``pre_log_factor`` (eV/A).
        """
        structure = self.relaxed_structure if structure is None else structure
        if structure is None or self.base_system is None:
            raise RuntimeError("Call build() and relax() first, or pass a structure.")
        base = self.base_system.dump("ase_Atoms")
        energies = []
        for atoms in (structure, base):
            atoms = atoms.copy()
            atoms.calc = self.calculator
            try:
                energies.append(atoms.get_potential_energies())
            except PropertyNotImplementedError:
                raise NotImplementedError(
                    f"{type(self.calculator).__name__} gives no per-atom energies; "
                    "energy_profile needs a calculator that does (e.g. LAMMPS, EMT)."
                ) from None
        centre = np.mean(self.core_positions, axis=0)[:2]
        reference_xy = base.positions[:, :2] - centre
        distances = np.linalg.norm(reference_xy, axis=1)
        line_length = float(structure.cell[2, 2])
        radii = np.atleast_1d(np.asarray(radii, dtype=float))
        excess = [float(np.sum((energies[0] - energies[1])[distances <= r])) / line_length for r in radii]
        return {
            "radius": radii,
            "excess_energy_per_length": np.array(excess),
            "pre_log_factor": self.pre_log_factor(),
        }

    def _as_atomman(self, structure):
        """Return ``structure`` as an atomman system in the box of the built monopole."""
        if len(structure) != self.disl_system.natoms:
            raise ValueError("structure does not match the built monopole.")
        system = deepcopy(self.disl_system)
        system.atoms.pos = np.array(structure.positions, dtype=float) + system.box.origin
        if not np.allclose(structure.cell[2], system.box.cvect):
            system.box_set(
                vects=np.array([system.box.avect, system.box.bvect, structure.cell[2]]),
                origin=system.box.origin,
                scale=False,
            )
        return system

    def plot_differential_displacement_map(self, structure=None, filename="dd_map.png", window=20.0):
        """Save a differential-displacement map of the core.

        Screws are shown with the line component of the DD, edges with the
        glide component.

        Args:
            structure: ASE structure to plot. Defaults to the relaxed one, then the built one.
            filename: Output figure name inside ``working_dir``.
            window: Half-width of the plotted region around the core in Angstrom.
        """
        structure = structure or self.relaxed_structure or self.structure
        if structure is None or self.base_system is None:
            raise RuntimeError("Call build() first.")
        system = self._as_atomman(structure)
        component = "z" if self.geometry.character == "screw" else "x"
        burgers_length = self.geometry.burgers_magnitude(self.a0)
        centre = np.mean(self.core_positions, axis=0) + self.disl_system.box.origin
        origin_z = float(self.disl_system.box.origin[2])
        half = window + 0.5 * np.ptp(self.core_positions[:, 0])
        with warnings.catch_warnings(), atomman_cmap_compat():
            warnings.simplefilter("ignore")
            dd = am.defect.DifferentialDisplacement(
                self.base_system, system, neighbors=system.neighborlist(cutoff=0.9 * self.a0), reference=1
            )
            dd.plot(
                component,
                ddmax=burgers_length / (4.0 if self.geometry.can_dissociate else 2.0),
                plotxaxis="x",
                plotyaxis="y",
                use0z=True,
                xlim=(centre[0] - half, centre[0] + half),
                ylim=(centre[1] - window, centre[1] + window),
                # One line period, with edges away from atomic layers.
                zlim=(origin_z + 0.37 * self.line_period, origin_z + 1.37 * self.line_period),
                figsize=10,
                arrowwidth=1 / 100,
                arrowscale=2.5,
            )
        plt.title(f"{self.material.id} {self.geometry.name}")
        path = self.path(filename)
        plt.savefig(path, dpi=200)
        return plt.gcf()
