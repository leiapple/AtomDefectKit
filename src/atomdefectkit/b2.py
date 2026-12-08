"""Ordered B2 structures and defect-property workflow coordination."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from ase import Atoms
from ase.data import atomic_numbers

from atomdefectkit import plotting
from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.materials import B2, Material, SlipSystem
from atomdefectkit.neb import PeierlsBarrier
from atomdefectkit.results import PeierlsBarrierResult
from atomdefectkit.stacking_fault import StackingFaultCurve
from atomdefectkit.units import EV_PER_A3_TO_GPA, J_TO_MJ

#: Kept for backward compatibility; use ``atomdefectkit.units.EV_PER_A3_TO_GPA``.
EV_PER_ANGSTROM3_TO_GPA = EV_PER_A3_TO_GPA

#: B2 slip translations use the shared :class:`atomdefectkit.materials.SlipSystem`.
B2SlipSystem = SlipSystem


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


class B2PeierlsBarrier(PeierlsBarrier):
    """Endpoint-based NEB that requires an explicit dislocation multiplicity."""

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
        return self.properties.get_calculator()

    def build_bulk(self, repetitions: Sequence[int] = (1, 1, 1)) -> Atoms:
        return self.crystal.build(repetitions)

    def calculate_equilibrium_lattice_constant(
        self,
        volume_scales: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Fit a cubic Birch-Murnaghan EOS for the ordered two-atom cell."""
        if volume_scales is None:
            volume_scales = np.linspace(0.97, 1.03, 13)
        return self.properties.calculate_equilibrium_a0_birch_murnaghan(
            self.build_bulk(),
            vol_range=np.asarray(volume_scales, dtype=float),
        )

    def calculate_elastic_constants(self, lattice_constant: float | None = None, verbose=False):
        """Calculate the cubic elastic matrix in GPa."""
        bulk = self.build_bulk()
        if lattice_constant is not None:
            bulk.set_cell(np.eye(3) * lattice_constant, scale_atoms=True)
        return self.properties.calculate_elastic_constants(bulk, verbose=verbose)

    def calculate_gamma_line(
        self,
        slip_system: B2SlipSystem,
        *,
        lattice_constant: float | None = None,
        layers: int | None = None,
        num_steps: int = 20,
        fmax: float = 0.01,
        steps: int = 1000,
        fix_normal: bool = False,
        write_xyz: bool = True,
        initial_translation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> list[float]:
        """Return an ordered-B2 gamma line in J/m^2, like every other stacking-fault curve.

        ``layers`` defaults to ``slip_system.layers``, or 24 if that is unset.
        """
        if layers is None:
            layers = slip_system.layers or 24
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
        directory_label = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in label
        )
        workflow = self.properties.create_stacking_fault_workflow(
            atoms=bulk,
            formula=self.crystal.formula,
            info=label,
            working_dir=self.working_dir / "gamma_lines" / directory_label,
        )
        return workflow.stacking_fault(
            a=slip_system.direction,
            b=slip_system.transverse_direction,
            miller=slip_system.plane,
            distance=slip_system.translation_distance(a0),
            layers=layers,
            num_steps=num_steps,
            fmax=fmax,
            steps=steps,
            fix_normal=fix_normal,
            write_xyz=write_xyz,
            initial_shift=initial_shift,
        )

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
            ``reaction_coordinate`` and ``energy_mJ_per_m2`` columns.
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
                {"slip_system": label, "reaction_coordinate": coordinate, "energy_mJ_per_m2": energy * J_TO_MJ}
                for coordinate, energy in zip(coordinates, energies)
            )

        output_dir = self.working_dir / "gamma_lines"
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_dir / "b2_gamma_lines.csv", index=False)
        return plotting.plot_stacking_fault(
            curves, output_dir / save_name, title=f"B2 {self.crystal.formula} gamma lines"
        )

    def calculate_gamma_lines(
        self,
        slip_systems: Sequence[B2SlipSystem],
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

    def create_peierls_workflow(
        self,
        initial_config: Atoms,
        final_config: Atoms,
        *,
        model_label: str = "uMLIP",
        replicas: int = 11,
        optimizer: str = "FIRE",
        dislocation_count: int,
    ) -> B2PeierlsBarrier:
        """Create NEB from externally constructed, atom-matched B2 endpoints."""
        return B2PeierlsBarrier(
            initial_config=initial_config,
            final_config=final_config,
            calculator=self.calculator,
            model_name=model_label,
            n_images=replicas,
            optimizer=optimizer,
            working_dir=self.working_dir / "peierls_barrier",
            dislocation_count=dislocation_count,
        )
