"""Ordered B2 structures and defect-property workflow coordination."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.data import atomic_numbers
from ase.geometry import find_mic

from atomdefectkit import plotting
from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.gamma_surface import DEFAULT_GRID, GammaSurfaceWorkflow, mirror_symmetry
from atomdefectkit.gamma_surface import DEFAULT_N_LAYERS as TILT_N_LAYERS
from atomdefectkit.materials import (
    B2,
    B2_APB_POSITION,
    B2_GAMMA_PATHS,
    B2_GAMMA_SURFACE_PLANE,
    B2_GAMMA_SURFACE_VECTORS,
    LA_ROSA_2025_CORE_ENERGIES_EV_PER_A,
    LA_ROSA_2025_CORE_RADII_A,
    Material,
    SlipSystem,
)
from atomdefectkit.neb import DEFAULT_MODEL_LABEL, DEFAULT_N_IMAGES, PeierlsBarrier
from atomdefectkit.quadrupole import B2_QUADRUPOLE_GEOMETRIES, build_quadrupole_cell
from atomdefectkit.results import GammaSurface, PeierlsBarrierResult, StackingFaultCurve
from atomdefectkit.stacking_fault import DEFAULT_MAX_STEPS, DEFAULT_N_LAYERS, DEFAULT_N_POINTS
from atomdefectkit.units import EV_PER_A3_TO_GPA
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import relax
from atomdefectkit.utils.paths import safe_label


@dataclass(frozen=True)
class B2Crystal:
    """An ordered AB crystal in the cubic B2 (CsCl) structure."""

    species: tuple[str, str]
    lattice_constant: float

    def __post_init__(self) -> None:
        if len(self.species) != 2:
            raise ValueError("B2Crystal requires exactly two species.")
        if self.species[0] == self.species[1]:
            raise ValueError("The two ordered B2 sublattices must use different species.")
        unknown = [symbol for symbol in self.species if symbol not in atomic_numbers]
        if unknown:
            raise ValueError(f"Unknown chemical symbol(s): {', '.join(unknown)}")
        if not np.isfinite(self.lattice_constant) or self.lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be a positive finite number.")

    @property
    def formula(self) -> str:
        """Chemical formula, e.g. ``"NiAl"``."""
        return "".join(self.species)

    def to_material(self) -> Material:
        """Return this crystal as a :class:`~atomdefectkit.materials.Material` with the B2 prototype."""
        return Material(self.formula, tuple(self.species), B2, self.lattice_constant)

    def build(self, repetitions: Sequence[int] = (1, 1, 1)) -> Atoms:
        """Build a conventional cubic B2 cell and preserve sublattice labels."""
        repeats = np.asarray(repetitions, dtype=int)
        if repeats.shape != (3,) or np.any(repeats <= 0):
            raise ValueError("repetitions must contain three positive integers.")
        atoms = B2.build(self.species, self.lattice_constant)
        return atoms.repeat(tuple(int(value) for value in repeats))


def estimate_sinusoidal_peierls_stress(
    peierls_energy_ev: float,
    *,
    line_length_angstrom: float,
    burgers_angstrom: float,
    migration_period_angstrom: float | None = None,
    dislocation_count: int = 1,
    energy_definition: str = "amplitude",
) -> float:
    """Estimate Peierls stress in GPa from a sinusoidal energy landscape.

    The force balance is ``tau * b = max(dU/dx)``, where ``U`` is energy per
    unit dislocation length. ``energy_definition='amplitude'`` corresponds to
    ``U(x) = E_P [1 - cos(2*pi*x/lambda)]`` and therefore reproduces
    ``tau_P = 2*pi*E_P/(b*lambda)``. Use ``'peak_to_valley'`` when the supplied
    value is the full NEB barrier, which is twice the sinusoidal amplitude.
    """
    positive_values = {
        "peierls_energy_ev": peierls_energy_ev,
        "line_length_angstrom": line_length_angstrom,
        "burgers_angstrom": burgers_angstrom,
    }
    for name, value in positive_values.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be a positive finite number.")
    if dislocation_count < 1:
        raise ValueError("dislocation_count must be a positive integer.")

    period = burgers_angstrom if migration_period_angstrom is None else migration_period_angstrom
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError("migration_period_angstrom must be positive and finite.")
    if energy_definition == "amplitude":
        amplitude_ev = peierls_energy_ev
    elif energy_definition == "peak_to_valley":
        amplitude_ev = 0.5 * peierls_energy_ev
    else:
        raise ValueError("energy_definition must be 'amplitude' or 'peak_to_valley'.")

    amplitude_per_length = amplitude_ev / (dislocation_count * line_length_angstrom)
    stress_ev_per_angstrom3 = (
        2.0 * np.pi * amplitude_per_length / (burgers_angstrom * period)
    )
    return float(stress_ev_per_angstrom3 * EV_PER_A3_TO_GPA)


def cubic_elastic_summary(cij) -> dict:
    """Return C11, C12, C44 (GPa) and the Zener ratio ``A = 2 C44 / (C11 - C12)``.

    These are the bulk quantities of La Rosa et al. (2025), Table 1.
    """
    cij = np.asarray(cij, dtype=float)
    c11, c12, c44 = float(cij[0, 0]), float(cij[0, 1]), float(cij[3, 3])
    return {"C11_GPa": c11, "C12_GPa": c12, "C44_GPa": c44, "zener_ratio": 2.0 * c44 / (c11 - c12)}


class B2PeierlsBarrier(PeierlsBarrier):
    """Endpoint-based NEB that requires an explicit dislocation multiplicity.

    Outputs go directly into ``working_dir``, with no ``screw_disloc/`` layer.
    """

    output_subdir = ""

    def __init__(self, *args, dislocation_count: int, **kwargs) -> None:
        super().__init__(*args, dislocation_count=dislocation_count, **kwargs)

    def barrier_profile(self, trajectory: str = "neb.traj") -> pd.DataFrame:
        """Return total and per-dislocation NEB energies without hidden scaling."""
        images = self._read_images(trajectory)
        total_energies = []
        for image in images:
            image.calc = self.calculator
            total_energies.append(image.get_potential_energy())
        total_energies = np.asarray(total_energies, dtype=float)
        relative_total = total_energies - np.min(total_energies)
        return pd.DataFrame(
            {
                "reaction_coordinate": np.linspace(0.0, 1.0, len(images)),
                "total_energy_eV": total_energies,
                "relative_total_energy_eV": relative_total,
                "relative_energy_per_dislocation_eV": (
                    relative_total / self.dislocation_count
                ),
            }
        )

    def plot_barrier(self, compound: str | None = None, trajectory: str = "neb.traj", **kwargs) -> PeierlsBarrierResult:
        """Save and plot the barrier per dislocation; see :meth:`PeierlsBarrier.plot_barrier`."""
        kwargs.setdefault("write_poscar", False)
        return super().plot_barrier(f"B2 {compound}" if compound else None, trajectory=trajectory, **kwargs)


class B2Workflow:
    """Coordinate bulk, gamma-line, and endpoint-based Peierls calculations."""

    def __init__(
        self,
        crystal: B2Crystal,
        *,
        model_name: str | None = None,
        model_parameters: dict | None = None,
        device: str = "cuda",
        calculator=None,
        working_dir: str | Path = ".",
    ) -> None:
        self.crystal = crystal
        self.working_dir = Path(working_dir)
        self.properties = BasicProperties(
            model_name=model_name,
            model_parameters=model_parameters,
            device=device,
            calculator=calculator,
            working_dir=self.working_dir,
        )

    @property
    def calculator(self):
        """Return the ASE calculator shared by all calculations."""
        return self.properties.calculator

    def build_bulk(self, repetitions: Sequence[int] = (1, 1, 1)) -> Atoms:
        """Build the ordered cell repeated ``repetitions`` times."""
        return self.crystal.build(repetitions)

    @renamed_kwargs(volume_scales="scales")
    def calculate_equilibrium_lattice_constant(
        self,
        scales: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Fit a cubic Birch-Murnaghan EOS for the ordered two-atom cell.

        Args:
            scales: Linear scale factors applied to the cell vectors. Defaults
                to :data:`atomdefectkit.bulk.DEFAULT_EOS_SCALES`.

        Returns:
            tuple[np.ndarray, np.ndarray, float]: Volumes, energies and the
            equilibrium lattice constant in Angstrom.
        """
        return self.properties.calculate_equilibrium_a0_birch_murnaghan(
            self.build_bulk(),
            scales=None if scales is None else np.asarray(scales, dtype=float),
        )

    def calculate_elastic_constants(self, lattice_constant: float | None = None, verbose=False):
        """Calculate the cubic elastic matrix in GPa."""
        bulk = self.build_bulk()
        if lattice_constant is not None:
            bulk.set_cell(np.eye(3) * lattice_constant, scale_atoms=True)
        return self.properties.calculate_elastic_constants(bulk, verbose=verbose)

    @renamed_kwargs(layers="n_layers", num_steps="n_points", steps="max_steps")
    def calculate_gamma_line(
        self,
        slip_system: SlipSystem,
        *,
        lattice_constant: float | None = None,
        n_layers: int | None = None,
        n_points: int | None = None,
        fmax: float = 0.01,
        max_steps: int = DEFAULT_MAX_STEPS,
        fix_normal: bool = False,
        write_xyz: bool = True,
        initial_translation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> list[float]:
        """Return an ordered-B2 gamma line in J/m^2, like every other stacking-fault curve.

        ``n_layers`` and ``n_points`` default to the slip system's ``layers`` and
        ``n_points``, then to :data:`atomdefectkit.stacking_fault.DEFAULT_N_LAYERS`
        and :data:`~atomdefectkit.stacking_fault.DEFAULT_N_POINTS`.
        ``initial_translation`` offsets the path within the slip plane, in
        lattice units.
        """
        n_layers = n_layers or slip_system.layers or DEFAULT_N_LAYERS
        n_points = n_points or slip_system.n_points or DEFAULT_N_POINTS
        a0 = self.crystal.lattice_constant if lattice_constant is None else lattice_constant
        bulk = self.build_bulk()
        bulk.set_cell(np.eye(3) * a0, scale_atoms=True)
        initial_translation = np.asarray(initial_translation, dtype=float)
        if initial_translation.shape != (3,) or not np.all(np.isfinite(initial_translation)):
            raise ValueError("initial_translation must contain three finite lattice components.")
        if not np.isclose(np.dot(initial_translation, slip_system.plane), 0.0):
            raise ValueError("initial_translation must lie in the slip plane.")
        direction = np.asarray(slip_system.direction, dtype=float)
        transverse = np.asarray(slip_system.transverse_direction, dtype=float)
        normal = np.asarray(slip_system.plane, dtype=float)
        basis = np.array([direction / np.linalg.norm(direction),
                          transverse / np.linalg.norm(transverse),
                          normal / np.linalg.norm(normal)])
        initial_shift = basis @ (a0 * initial_translation)
        label = slip_system.name or "B2"
        workflow = self.properties.create_stacking_fault_workflow(
            atoms=bulk,
            material=self.crystal.formula,
            label=label,
            working_dir=self.working_dir / "gamma_lines" / safe_label(label),
        )
        return workflow.calculate(
            direction=slip_system.direction,
            transverse_direction=slip_system.transverse_direction,
            plane=slip_system.plane,
            translation=slip_system.translation_distance(a0),
            n_layers=n_layers,
            n_points=n_points,
            fmax=fmax,
            max_steps=max_steps,
            fix_normal=fix_normal,
            write_xyz=write_xyz,
            initial_shift=initial_shift,
        ).energies.tolist()

    def plot_gamma_lines(
        self,
        gamma_lines: Mapping[str, Sequence[float]],
        *,
        save_name: str = "b2_gamma_lines.png",
    ) -> str:
        """Save the gamma lines to ``gamma_lines/b2_gamma_lines.csv`` and plot them.

        Args:
            gamma_lines: Energies in J/m^2 keyed by slip-system label, as
                returned by :meth:`calculate_gamma_lines`.
            save_name: Figure filename inside ``gamma_lines/``.

        Returns:
            str: Path to the saved figure. The CSV holds ``slip_system``,
            ``reaction_coordinate`` and ``energy_J_per_m2`` columns.
        """
        if not gamma_lines:
            raise ValueError("gamma_lines must contain at least one curve.")

        curves = {}
        rows = []
        for label, values in gamma_lines.items():
            energies = np.asarray(values, dtype=float)
            if energies.ndim != 1 or len(energies) < 2 or not np.all(np.isfinite(energies)):
                raise ValueError(f"Gamma line '{label}' must contain finite 1D data.")
            coordinates = np.linspace(0.0, 1.0, len(energies))
            curves[label] = StackingFaultCurve.from_arrays(coordinates, energies, label=label)
            rows.extend(
                {"slip_system": label, "reaction_coordinate": coordinate, "energy_J_per_m2": energy}
                for coordinate, energy in zip(coordinates, energies, strict=True)
            )

        output_dir = self.working_dir / "gamma_lines"
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_dir / "b2_gamma_lines.csv", index=False)
        return plotting.plot_stacking_fault(
            curves, output_dir / save_name, title=f"B2 {self.crystal.formula} gamma lines"
        )

    def calculate_gamma_lines(
        self,
        slip_systems: Sequence[SlipSystem],
        **kwargs,
    ) -> dict[str, list[float]]:
        """Calculate several gamma lines and create one comparison figure."""
        if not slip_systems:
            raise ValueError("slip_systems must contain at least one slip system.")
        labels = [slip.name or f"path_{index}" for index, slip in enumerate(slip_systems)]
        if len(set(labels)) != len(labels):
            raise ValueError("Each gamma-line slip system must have a unique name.")

        results = {
            label: self.calculate_gamma_line(slip, **kwargs)
            for label, slip in zip(labels, slip_systems, strict=True)
        }
        self.plot_gamma_lines(results)
        return results

    def create_gamma_surface_workflow(
        self,
        *,
        lattice_constant: float | None = None,
        plane: Sequence[int] = B2_GAMMA_SURFACE_PLANE,
        vectors: Sequence[Sequence[int]] = B2_GAMMA_SURFACE_VECTORS,
        n_layers: int = TILT_N_LAYERS,
        label: str | None = None,
    ) -> GammaSurfaceWorkflow:
        """Build the (110) tilt cell of La Rosa et al. (2025), Appendix A.1.

        Args:
            lattice_constant: Lattice constant in Angstrom; defaults to the crystal's.
            plane: Slip plane; (110) by default.
            vectors: In-plane periods ``a1, a2``; a[001] and a[1-10] by default.
            n_layers: Minimum number of planes in the periodic cell (40 in the paper).
            label: Result label.
        """
        a0 = self.crystal.lattice_constant if lattice_constant is None else lattice_constant
        bulk = self.build_bulk()
        bulk.set_cell(np.eye(3) * a0, scale_atoms=True)
        return GammaSurfaceWorkflow(
            bulk,
            self.calculator,
            plane,
            vectors[0],
            vectors[1],
            n_layers=n_layers,
            material=self.crystal.formula,
            label=label or self.crystal.formula,
            working_dir=self.working_dir / "gamma_surface",
        )

    def calculate_gamma_surface(
        self,
        *,
        lattice_constant: float | None = None,
        n_u: int = DEFAULT_GRID,
        n_v: int = DEFAULT_GRID,
        n_layers: int = TILT_N_LAYERS,
        fmax: float = 1e-3,
        max_steps: int = 2000,
        use_symmetry: bool = True,
    ) -> GammaSurface:
        """Compute the (110) gamma surface with the tilt-cell method and save it.

        Writes ``gamma_surface/b2_gamma_surface.csv`` (columns ``u, v, x_A, y_A,
        energy_J_per_m2``) and ``gamma_surface/b2_gamma_surface.png``.
        ``use_symmetry`` computes one quarter of the grid and mirrors it; valid
        for the default (110) plane with a[001] and a[1-10].
        """
        workflow = self.create_gamma_surface_workflow(lattice_constant=lattice_constant, n_layers=n_layers)
        surface = workflow.calculate_surface(
            n_u, n_v, fmax=fmax, max_steps=max_steps,
            symmetry=mirror_symmetry(n_u, n_v) if use_symmetry else None,
        )
        surface.to_csv(workflow.path("b2_gamma_surface.csv"))
        plotting.plot_gamma_surface(
            surface,
            workflow.path("b2_gamma_surface.png"),
            title=f"B2 {self.crystal.formula} (110) gamma surface",
            marks={"APB": B2_APB_POSITION},
        )
        return surface

    def calculate_gamma_paths(
        self,
        paths: Mapping[str, Sequence[float]] = B2_GAMMA_PATHS,
        *,
        lattice_constant: float | None = None,
        n_points: int = 20,
        n_layers: int = TILT_N_LAYERS,
        fmax: float = 1e-3,
        max_steps: int = 2000,
    ) -> dict[str, list[float]]:
        """Compute straight gamma paths in the (110) tilt cell, as in La Rosa et al. (2025), Fig. 2.

        Args:
            paths: ``{name: (u, v)}`` end points in units of a[001] and a[1-10].
                Defaults to the [001], [1-10] and [1-11] paths.
            lattice_constant: Lattice constant in Angstrom; defaults to the crystal's.
            n_points: Increments per path; each path has ``n_points + 1`` energies.
            n_layers: Minimum number of planes in the periodic cell.
            fmax: Force tolerance in eV/Angstrom.
            max_steps: Maximum optimizer steps per point.

        Returns:
            dict[str, list[float]]: Energies in J/m^2 per path, also written to
            ``gamma_lines/b2_gamma_lines.csv`` and plotted.
        """
        workflow = self.create_gamma_surface_workflow(lattice_constant=lattice_constant, n_layers=n_layers)
        results = {
            name: workflow.calculate_path(end, n_points, fmax=fmax, max_steps=max_steps, label=name).energies.tolist()
            for name, end in paths.items()
        }
        self.plot_gamma_lines(results)
        return results

    def calculate_apb_energy(
        self,
        *,
        lattice_constant: float | None = None,
        n_layers: int = TILT_N_LAYERS,
        fmax: float = 1e-3,
        max_steps: int = 2000,
    ) -> float:
        """Return the (110) 1/2<111> APB energy in J/m^2 from the tilt cell."""
        workflow = self.create_gamma_surface_workflow(lattice_constant=lattice_constant, n_layers=n_layers)
        return workflow.fault_energy(*B2_APB_POSITION, fmax=fmax, max_steps=max_steps)

    def calculate_peierls_barrier(
        self,
        dislocation: str,
        elastic_constants,
        *,
        lattice_constant: float | None = None,
        n_glide: int = 8,
        line_repeats: int = 1,
        partial_separation: float = 0.0,
        n_images: int = 9,
        fmax: float = 1e-3,
        neb_fmax: float = 5e-3,
        max_steps: int = 5000,
        label: str = DEFAULT_MODEL_LABEL,
    ) -> dict:
        """Peierls barrier of one dislocation type from NEB in a periodic quadrupole.

        Both cores of the dipole glide by one Peierls period ``lambda``, the
        shortest lattice translation along the glide direction; the cell is
        fixed. Outputs go to ``peierls_barrier/<dislocation>/``.

        Args:
            dislocation: Key of :data:`atomdefectkit.quadrupole.B2_QUADRUPOLE_GEOMETRIES`.
            elastic_constants: 6x6 elastic constants in GPa, used for the
                anisotropic displacement field.
            lattice_constant: Lattice constant in Angstrom; defaults to the crystal's.
            n_glide: Minimum dipole separation in Peierls periods.
            line_repeats: Lattice periods along the line.
            partial_separation: Start each a<111> dislocation as two b/2
                partials this far apart (Angstrom); 0 builds a compact core.
            n_images: NEB images, endpoints included.
            fmax: Force tolerance for the endpoints, eV/Angstrom.
            neb_fmax: Force tolerance for the NEB, eV/Angstrom.
            max_steps: Maximum optimizer steps.
            label: Model label for the plot.

        Returns:
            dict: ``E_P`` per unit length both as the peak-to-valley barrier and
            as the sinusoidal amplitude (half of it), the Burgers vector
            ``b``, the period ``lambda``, ``tau_P = 2 pi E_amp / (b lambda)``
            (``2 pi E_P / b^2`` when ``lambda = b``), and ``tau_P_max_slope_GPa``,
            the steepest slope of the NEB profile divided by ``b L``.
        """
        if dislocation not in B2_QUADRUPOLE_GEOMETRIES:
            raise ValueError(f"Unknown dislocation '{dislocation}'; choose from {sorted(B2_QUADRUPOLE_GEOMETRIES)}.")
        geometry = B2_QUADRUPOLE_GEOMETRIES[dislocation]
        a0 = self.crystal.lattice_constant if lattice_constant is None else lattice_constant
        bulk = self.build_bulk()
        bulk.set_cell(np.eye(3) * a0, scale_atoms=True)
        quadrupole = build_quadrupole_cell(
            bulk, geometry, elastic_constants, n_glide=n_glide, line_repeats=line_repeats,
            partial_separation=partial_separation,
        )
        initial = quadrupole.configuration(0.0)
        final = quadrupole.configuration(quadrupole.glide_distance)
        workflow = B2PeierlsBarrier(
            initial_config=initial,
            final_config=final,
            calculator=self.calculator,
            label=label,
            n_images=n_images,
            working_dir=self.working_dir / "peierls_barrier" / safe_label(dislocation),
            dislocation_count=2,
        )
        for name, atoms in (("initial", initial), ("final", final)):
            relax(atoms, self.calculator, fmax=fmax, steps=max_steps, logfile=workflow.path(f"{name}_relax.log"))
        displacement, _ = find_mic(final.positions - initial.positions, initial.cell, pbc=True)
        endpoint_shift = float(np.linalg.norm(displacement, axis=1).max())
        endpoint_difference = float(final.get_potential_energy() - initial.get_potential_energy())
        if endpoint_shift < 0.1:
            warnings.warn(
                f"{dislocation}: the relaxed endpoints are the same structure (largest atomic "
                f"difference {endpoint_shift:.3f} A); the cores moved during relaxation. "
                "Use a larger cell (n_glide) or check the core site.",
                stacklevel=2,
            )
        workflow.run_neb(fmax=neb_fmax, max_steps=max_steps, require_same_cell=True)
        profile = workflow.barrier_profile()
        profile.to_csv(workflow.path("barrier_profile.csv"), index=False)
        workflow.plot_barrier(compound=self.crystal.formula)

        line_length = quadrupole.line_length
        burgers = float(np.linalg.norm(geometry.burgers) * a0)
        period = quadrupole.glide_distance
        barrier = float(profile["relative_energy_per_dislocation_eV"].max())
        peak_to_valley = barrier / line_length
        # Peierls stress from the steepest slope of the NEB profile: tau = max(dE/dx) / (b L).
        positions = profile["reaction_coordinate"].to_numpy() * period
        slope = np.gradient(profile["relative_energy_per_dislocation_eV"].to_numpy(), positions)
        tau_max_slope = float(np.abs(slope).max() / (burgers * line_length) * EV_PER_A3_TO_GPA)
        return {
            "dislocation": dislocation,
            "character": geometry.character,
            "burgers_A": burgers,
            "peierls_period_A": period,
            "line_length_A": line_length,
            "n_atoms": len(initial),
            "dipole_separation_A": quadrupole.separation,
            "initial_partial_separation_A": quadrupole.partial_separation,
            "barrier_eV_per_dislocation": barrier,
            "E_P_peak_to_valley_eV_per_A": peak_to_valley,
            "E_P_amplitude_eV_per_A": 0.5 * peak_to_valley,
            "tau_P_sinusoidal_GPa": estimate_sinusoidal_peierls_stress(
                barrier, line_length_angstrom=line_length, burgers_angstrom=burgers,
                migration_period_angstrom=period, energy_definition="peak_to_valley",
            ),
            "tau_P_max_slope_GPa": tau_max_slope,
            "endpoint_energy_difference_eV": endpoint_difference,
            "endpoint_max_atomic_shift_A": endpoint_shift,
            "profile_eV_per_dislocation": profile["relative_energy_per_dislocation_eV"].tolist(),
        }

    def calculate_core_energy(
        self,
        dislocation: str,
        elastic_constants,
        *,
        lattice_constant: float | None = None,
        paper_cell: bool = False,
        cell: Mapping[str, float] | None = None,
        radii: Sequence[float] | None = None,
        core_radius: float | None = None,
        partial_separation: float | None = None,
        fmax: float = 0.01,
        max_steps: int = 5000,
        relax_line_length: bool = True,
    ) -> dict:
        """Core energy of one dislocation from a relaxed monopole (La Rosa et al. 2025, App. A.2).

        One straight dislocation sits in a cylinder of mobile atoms inside a
        shell held at the anisotropic Volterra field
        (:class:`atomdefectkit.dislocation.DislocationMonopole`). After
        relaxation, the excess energy per length inside radius ``R`` is
        ``E_atm(R)`` and

        ``E_core(r_core) = E_atm(R) - E(beta) ln(R / r_core)``,  for ``R >= r_core``,

        with ``E(beta)`` the anisotropic pre-logarithmic factor (Eq. A.1). The
        reported core energy is the mean of this curve over ``R >= r_core``.
        The calculator must give per-atom energies (EAM from
        :func:`atomdefectkit.utils.eam.load_eam`, GRACE, or another model that does).
        Outputs go to ``dislocation/<dislocation>/``.

        Args:
            dislocation: Name in ``B2.dislocations``, e.g. ``"edge_001_110"``.
            elastic_constants: 6x6 elastic constants in GPa.
            lattice_constant: Lattice constant in Angstrom; defaults to the crystal's.
            paper_cell: Use the paper's 28 nm cell (Table A.7, ~0.5 M atoms)
                instead of the quick 40 Angstrom cell with the paper's line length.
            cell: ``radius``, ``line_length`` and ``boundary_width`` (Angstrom)
                of the monopole, overriding ``paper_cell``.
            radii: Radii ``R`` in Angstrom; default every 2 Angstrom from 4 to
                5 Angstrom inside the mobile radius.
            core_radius: ``r_core`` in Angstrom. Defaults to the paper's value
                for registered compounds, else to the radius where the curve
                levels off (within 0.02 eV/Angstrom of its outer mean).
            partial_separation: Start an a<111> dislocation as two partials this
                far apart (Angstrom); ``None`` builds the compact core.
            fmax: Force tolerance for the relaxation, eV/Angstrom.
            max_steps: Maximum optimizer steps.
            relax_line_length: Relax the cell length along the line, as in the paper.

        Returns:
            dict: ``core_energy_eV_per_A``, ``core_radius_A`` and its source,
            ``pre_log_factor_eV_per_A``, the curves ``radius_A``,
            ``E_atm_eV_per_A`` and ``E_core_curve_eV_per_A``, the plateau spread,
            the cell size and, for registered compounds, the paper's values.
        """
        from atomdefectkit.dislocation import QUICK_BOUNDARY_WIDTH, QUICK_RADIUS, DislocationMonopole, la_rosa_2025_cell

        a0 = self.crystal.lattice_constant if lattice_constant is None else float(lattice_constant)
        material = self.crystal.to_material()
        monopole = DislocationMonopole(
            material, a0, elastic_constants, self.calculator, dislocation, working_dir=self.working_dir
        )
        if cell is None:
            try:
                cell = la_rosa_2025_cell(material.id, dislocation, quick=not paper_cell)
            except KeyError:
                cell = {"line_length": 20.0, "radius": QUICK_RADIUS, "boundary_width": QUICK_BOUNDARY_WIDTH}
        atoms = monopole.build(**cell, partial_separation=partial_separation)
        relaxed = monopole.relax(fmax=fmax, max_steps=max_steps, relax_line_length=relax_line_length)
        relaxed.write(monopole.path("relaxed.extxyz"))
        try:
            monopole.plot_differential_displacement_map()
        except Exception as error:  # the plot is a by-product
            warnings.warn(f"{dislocation}: no DD map ({error}).", stacklevel=2)

        radius = float(cell["radius"])
        if radii is None:
            radii = np.arange(4.0, radius - 5.0 + 1e-9, 2.0)
        profile = monopole.energy_profile(radii)
        radii = np.asarray(profile["radius"], dtype=float)
        e_atm = np.asarray(profile["excess_energy_per_length"], dtype=float)
        pre_log = float(profile["pre_log_factor"])
        # f(R) = E_atm(R) - E ln R is constant for R >= r_core; E_core(r) = f + E ln r.
        level = e_atm - pre_log * np.log(radii)
        outer = level[radii >= radii[0] + 2.0 * (radii[-1] - radii[0]) / 3.0].mean()
        reference_radius = LA_ROSA_2025_CORE_RADII_A.get(material.id, {}).get(dislocation)
        if core_radius is not None:
            r_core, source = float(core_radius), "given"
        elif reference_radius is not None:
            r_core, source = float(reference_radius), "La Rosa et al. 2025"
        else:
            settled = np.abs(level - outer) < 0.02
            index = len(radii) - int(np.argmin(settled[::-1])) if not settled.all() else 0
            r_core, source = float(radii[min(index, len(radii) - 1)]), "plateau onset"
        curve = e_atm - pre_log * np.log(radii / r_core)
        plateau = curve[radii >= r_core]
        if plateau.size == 0:
            raise ValueError(f"core_radius {r_core} A is beyond the largest radius {radii[-1]} A.")
        pd.DataFrame(
            {"radius_A": radii, "E_atm_eV_per_A": e_atm, "E_core_eV_per_A": curve}
        ).to_csv(monopole.path("core_energy.csv"), index=False)
        result = {
            "dislocation": dislocation,
            "character": monopole.geometry.character,
            "n_atoms": len(atoms),
            "mobile_radius_A": radius,
            "line_length_A": float(relaxed.cell[2, 2]),
            "initial_partial_separation_A": partial_separation,
            "pre_log_factor_eV_per_A": pre_log,
            "core_radius_A": r_core,
            "core_radius_source": source,
            "core_energy_eV_per_A": float(plateau.mean()),
            "core_energy_plateau_spread_eV_per_A": float(np.ptp(plateau)),
            "radius_A": radii.tolist(),
            "E_atm_eV_per_A": e_atm.tolist(),
            "E_core_curve_eV_per_A": curve.tolist(),
        }
        reference = LA_ROSA_2025_CORE_ENERGIES_EV_PER_A.get(material.id, {}).get(dislocation)
        if reference is not None:
            result["paper_core_energy_eV_per_A"] = reference
            result["paper_core_radius_A"] = reference_radius
        return result

    @renamed_kwargs(model_label="label", replicas="n_images")
    def create_peierls_workflow(
        self,
        initial_config: Atoms,
        final_config: Atoms,
        *,
        label: str = DEFAULT_MODEL_LABEL,
        n_images: int = DEFAULT_N_IMAGES,
        optimizer: str = "FIRE",
        dislocation_count: int,
    ) -> B2PeierlsBarrier:
        """Create NEB from externally constructed, atom-matched B2 endpoints.

        Args:
            initial_config: Relaxed initial dislocation cell.
            final_config: Relaxed final cell, atom-matched to ``initial_config``.
            label: Model label for results and plot titles.
            n_images: NEB images, endpoints included.
            optimizer: ASE optimizer label.
            dislocation_count: Dislocations in the cell; energies are divided by it.

        Returns:
            B2PeierlsBarrier: NEB workflow writing to ``peierls_barrier/``.
        """
        return B2PeierlsBarrier(
            initial_config=initial_config,
            final_config=final_config,
            calculator=self.calculator,
            label=label,
            n_images=n_images,
            optimizer=optimizer,
            working_dir=self.working_dir / "peierls_barrier",
            dislocation_count=dislocation_count,
        )
