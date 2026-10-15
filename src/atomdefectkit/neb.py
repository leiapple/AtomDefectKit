"""Peierls barrier workflows for BCC screw dislocations."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from ase.filters import FrechetCellFilter
from ase import units
from ase.constraints import FixAtoms
from ase.io import read
from ase.mep import NEB
import matplotlib.pyplot as plt
from matscipy.elasticity import rotate_elastic_constants
import numpy as np
import pandas as pd
from atomdefectkit.utils.optimizers import build_optimizer, normalize_optimizer_name
from atomdefectkit.utils.paths import WorkingDirectoryMixin


class BCCScrewDislocPeierlsBarrier(WorkingDirectoryMixin):
    """Calculate Peierls barriers with a NEB workflow."""

    def __init__(
        self,
        initial_config,
        final_config,
        calc=None,
        model_name="uMLFFs",
        Nreplica=16,
        optimizer="FIRE",
        working_dir=".",
    ):
        if len(initial_config) != len(final_config):
            raise ValueError("Initial and final NEB configurations must have equal atom counts.")
        if initial_config.get_chemical_symbols() != final_config.get_chemical_symbols():
            raise ValueError(
                "Initial and final NEB configurations must have identical chemical "
                "symbols in the same atom order."
            )
        self.initial_config = initial_config
        self.final_config = final_config
        self.model_name = model_name
        self.Nreplica = Nreplica
        self.calc = calc
        self.optimizer = normalize_optimizer_name(optimizer)
        self.init_working_dir(working_dir, "screw_disloc")

    def insert_light_element(
        self,
        light_element,
        initial_core_position,
        final_core_position,
        **kwargs,
    ):
        """Insert one light atom near the core in both NEB endpoints.

        Separate Cartesian core positions are accepted because the dislocation
        core translates between endpoint cells. The inserted atom is appended at
        the same atom index in both structures, preserving NEB chemical identity.
        Call this before endpoint relaxation.

        Returns:
            tuple: Updated initial and final ASE configurations.
        """
        from atomdefectkit.screw import insert_light_element_at_dislocation_core

        kwargs.pop("inplace", None)
        initial = insert_light_element_at_dislocation_core(
            self.initial_config,
            light_element,
            initial_core_position,
            inplace=False,
            **kwargs,
        )
        final = insert_light_element_at_dislocation_core(
            self.final_config,
            light_element,
            final_core_position,
            inplace=False,
            **kwargs,
        )
        if initial.get_chemical_symbols() != final.get_chemical_symbols():
            raise ValueError(
                "Light-element insertion produced inconsistent NEB endpoint chemistry."
            )
        self.initial_config = initial
        self.final_config = final
        return initial, final

    @staticmethod
    def _project_root() -> Path:
        return Path(__file__).resolve().parents[2]

    def _reference_barrier_path(self, element: str) -> Path | None:
        filename = f"{element}_bcc_VASP.csv"

        for package_name in (
            "atomdefectkit.data.PeierlsPotential",
            "atomdefectkit.data.peierls_potential",
        ):
            try:
                packaged = resources.files(package_name).joinpath(filename)
            except ModuleNotFoundError:
                continue
            if packaged.is_file():
                return Path(packaged)

        candidate = self._project_root() / "data" / "PeierlsPotential" / filename
        return candidate if candidate.exists() else None

    def relax_initial_final(self, fmax=0.001, steps=10000):
        for label, config in [("initial", self.initial_config), ("final", self.final_config)]:
            config.calc = self.calc
            opt = build_optimizer(
                FrechetCellFilter(config),
                self.optimizer,
                logfile=self.path(f"{label}_{self.optimizer.lower()}_relax.log"),
            )
            opt.run(fmax=fmax, steps=steps)

        E_diff = self.final_config.get_potential_energy() - self.initial_config.get_potential_energy()
        if abs(E_diff) > 1e-3:
            print(f"WARNING: Initial and final energies differ by {E_diff * 1000:.2f} meV")
        return E_diff

    def _normalize_atom_index(self, atom_index):
        index = int(atom_index)
        if index < 0:
            index += len(self.initial_config)
        if not 0 <= index < len(self.initial_config):
            raise IndexError(
                f"Light-atom index {atom_index} is outside a "
                f"{len(self.initial_config)}-atom structure."
            )
        return index

    def relax_light_element_endpoints(
        self,
        light_atom_index=-1,
        fmax=0.01,
        steps=1000,
    ):
        """Relax only the light atom while keeping host positions and cells fixed."""
        light_atom_index = self._normalize_atom_index(light_atom_index)
        fixed_indices = [
            index for index in range(len(self.initial_config))
            if index != light_atom_index
        ]

        for label, config in (("initial", self.initial_config), ("final", self.final_config)):
            original_cell = config.cell.array.copy()
            original_host_positions = config.positions[fixed_indices].copy()
            config.set_constraint(FixAtoms(indices=fixed_indices))
            config.calc = self.calc
            optimizer = build_optimizer(
                config,
                self.optimizer,
                logfile=self.path(
                    f"{label}_light_element_{self.optimizer.lower()}_relax.log"
                ),
            )
            optimizer.run(fmax=fmax, steps=steps)

            if not np.array_equal(config.cell.array, original_cell):
                raise RuntimeError("Light-element relaxation unexpectedly changed the cell.")
            if not np.array_equal(
                config.positions[fixed_indices],
                original_host_positions,
            ):
                raise RuntimeError(
                    "Light-element relaxation unexpectedly moved fixed host atoms."
                )

        energy_difference = (
            self.final_config.get_potential_energy()
            - self.initial_config.get_potential_energy()
        )
        return float(energy_difference)

    @staticmethod
    def _fix_pbc_issues(initial, final):
        cell = final.get_cell()
        pos_i = initial.get_positions()
        pos_f = final.get_positions()
        delta = pos_f - pos_i

        for i, vec in enumerate(delta):
            min_dist = float("inf")
            best_shift = np.zeros(3)
            for a, b, c in np.ndindex(3, 3, 3):
                shift = (a - 1) * cell[0] + (b - 1) * cell[1] + (c - 1) * cell[2]
                dist = np.linalg.norm(vec + shift)
                if dist < min_dist:
                    min_dist = dist
                    best_shift = shift
            pos_f[i] += best_shift
        return pos_f

    @staticmethod
    def _interpolate(
        initial,
        final,
        ratio,
        preserve_constraints=False,
        remove_translation=True,
    ):
        pos_i = initial.get_positions()
        pos_f = final.get_positions()
        delta = pos_f - pos_i
        translation = np.mean(delta, axis=0) if remove_translation else np.zeros(3)
        interp_pos = pos_i + ratio * (delta - translation)
        image = initial.copy()
        if not preserve_constraints and image.constraints:
            del image.constraints
        image.set_positions(interp_pos, apply_constraint=preserve_constraints)
        return image

    def run_neb(
        self,
        fmax=0.001,
        steps=10000,
        spring_constant=0.5,
        preserve_constraints=False,
        remove_translation=True,
        require_same_cell=False,
    ):
        initial = self.initial_config.copy()
        final = self.final_config.copy()
        if require_same_cell and not np.array_equal(
            initial.cell.array,
            final.cell.array,
        ):
            raise ValueError("Fixed-cell NEB endpoints must have identical cells.")
        if not require_same_cell:
            final.set_cell(initial.get_cell(), scale_atoms=True)
        final.set_positions(self._fix_pbc_issues(initial, final))

        images = [
            self._interpolate(
                initial,
                final,
                ratio,
                preserve_constraints=preserve_constraints,
                remove_translation=remove_translation,
            )
            for ratio in np.linspace(0, 1, self.Nreplica)
        ]
        for image in images:
            image.calc = self.calc

        neb = NEB(images, k=spring_constant, allow_shared_calculator=True, climb=True)
        optimizer = build_optimizer(
            neb,
            self.optimizer,
            logfile=self.path(f"neb_{self.optimizer.lower()}_relax.log"),
            trajectory=self.path("neb.traj"),
        )
        optimizer.run(fmax=fmax, steps=steps)
        return images

    def run_light_element_neb(
        self,
        light_atom_index=-1,
        fmax=0.02,
        steps=5000,
        spring_constant=0.1,
    ):
        """Run fixed-cell NEB with only the selected light atom movable."""
        light_atom_index = self._normalize_atom_index(light_atom_index)
        fixed_indices = [
            index for index in range(len(self.initial_config))
            if index != light_atom_index
        ]
        if not np.array_equal(
            self.initial_config.cell.array,
            self.final_config.cell.array,
        ):
            raise ValueError("Light-element diffusion endpoints must have identical cells.")
        if not np.array_equal(
            self.initial_config.positions[fixed_indices],
            self.final_config.positions[fixed_indices],
        ):
            raise ValueError(
                "Light-element diffusion endpoints must have identical host positions."
            )

        for config in (self.initial_config, self.final_config):
            config.set_constraint(FixAtoms(indices=fixed_indices))

        return self.run_neb(
            fmax=fmax,
            steps=steps,
            spring_constant=spring_constant,
            preserve_constraints=True,
            remove_translation=False,
            require_same_cell=True,
        )

    def plot_barrier(
        self,
        element,
        trajectory="neb.traj",
        write_poscar=True,
        save_csv=True,
        compare_vasp=True,
        vasp_data_file=None,
    ):
        images = read(f"{self.path(trajectory)}@-{self.Nreplica}:")
        reaction_coords = np.linspace(0, 1, self.Nreplica)
        energies = []

        for i, image in enumerate(images):
            image.calc = self.calc
            energies.append(image.get_potential_energy())
            if write_poscar:
                image.write(self.path(f"neb_{i}.poscar"))

        energies = np.array(energies)
        energies = 1000 * (energies - min(energies)) / 2

        if save_csv:
            df = pd.DataFrame({"Reaction_Coordinate": reaction_coords, "Energy_meV": energies})
            csv_path = self.path("peierls_barrier_data.csv")
            df.to_csv(csv_path, index=False)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(reaction_coords, energies, "-o", label=self.model_name)
        if compare_vasp:
            reference_path = Path(vasp_data_file) if vasp_data_file else self._reference_barrier_path(element)
            if reference_path is not None and reference_path.exists():
                reference_data = np.loadtxt(reference_path)
                reference_reaction_coords = reference_data[:, 1] / max(reference_data[:, 1])
                reference_energies = reference_data[:, 2] * 1000 / 2
                ax.plot(reference_reaction_coords, reference_energies, "-s", label="DFT")
        ax.set_xlabel("Reaction coordinate")
        ax.set_ylabel("Energy (meV)")
        ax.set_title(
            f"Peierls Barrier in {element} predicted by {self.model_name} + {self.optimizer}",
            fontsize=12,
        )
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(self.path("peierls_barrier.png"), dpi=300)
        return fig, ax

    def plot_light_element_diffusion_barrier(
        self,
        trajectory="neb.traj",
        light_element=None,
        save_csv=True,
    ):
        """Plot a one-atom core-diffusion barrier without dipole normalization."""
        images = read(f"{self.path(trajectory)}@-{self.Nreplica}:")
        reaction_coordinates = np.linspace(0.0, 1.0, self.Nreplica)
        energies = []
        for image in images:
            image.calc = self.calc
            energies.append(image.get_potential_energy())

        energies = np.asarray(energies, dtype=float)
        relative_energies = energies - energies[0]
        transition_energy = float(np.max(energies))
        forward_barrier = transition_energy - float(energies[0])
        reverse_barrier = transition_energy - float(energies[-1])
        data = pd.DataFrame(
            {
                "Reaction_Coordinate": reaction_coordinates,
                "Energy_eV": energies,
                "Relative_Energy_eV": relative_energies,
            }
        )
        data.attrs.update(
            {
                "forward_barrier_eV": forward_barrier,
                "reverse_barrier_eV": reverse_barrier,
            }
        )
        if save_csv:
            data.to_csv(self.path("light_element_diffusion_barrier.csv"), index=False)

        symbol = light_element or self.initial_config[-1].symbol
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(reaction_coordinates, relative_energies, "-o", label=self.model_name)
        ax.set_xlabel("Reaction coordinate")
        ax.set_ylabel("Energy relative to initial site (eV)")
        ax.set_title(f"{symbol} diffusion in dislocation core", fontsize=12)
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.path("light_element_diffusion_barrier.png"), dpi=300)
        return fig, ax, data

    def plot_core_trajectory(
        self,
        Cij,
        a0_eq,
        trajectory="neb.traj",
        slip_plane=(1, -1, 0),
        slip_direction=(-1, -1, 2),
        save_csv=True,
        csv_name="dislocation_line_profile.csv",
        figure_name="dislocation_line_profile.png",
        stress_csv_name="dislocation_line_stress_profile.csv",
        use_stored_results=False,
    ):
        """Plot the screw-core trajectory extracted from NEB image stresses.

        Args:
            Cij: 6x6 elastic-constants array in Voigt notation.
            a0_eq: Equilibrium lattice constant in Angstrom.
            trajectory: NEB trajectory filename relative to ``working_dir``.
            slip_plane: Slip-plane normal used for the rotated elastic constants.
            slip_direction: In-plane slip direction.
            save_csv: Whether to save the derived profile as a CSV file.
            csv_name: Output CSV filename saved inside ``working_dir``.
            figure_name: Output figure filename saved inside ``working_dir``.
            stress_csv_name: Output CSV containing raw stress and delta values.
            use_stored_results: When True, prefer the stored ``SinglePointCalculator``
                results carried by ``neb.traj`` images. By default this method
                follows the original reference workflow and recomputes the stresses
                with ``self.calc``.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes, pandas.DataFrame]:
                Figure, axes, and tabulated trajectory data.
        """
        slip_plane = np.asarray(slip_plane, dtype=float)
        slip_direction = np.asarray(slip_direction, dtype=float)
        line_direction = np.cross(slip_plane, slip_direction)

        slip_plane /= np.linalg.norm(slip_plane)
        slip_direction /= np.linalg.norm(slip_direction)
        line_direction /= np.linalg.norm(line_direction)

        rotation = np.array([slip_direction, slip_plane, line_direction])
        C6 = rotate_elastic_constants(np.asarray(Cij, dtype=float), rotation) * units.GPa
        
        images = read(f"{self.path(trajectory)}@-{self.Nreplica}:")
        delta_x_list = []
        delta_y_list = []
        burgers_vector_magnitude = a0_eq * np.sqrt(3.0) / 2.0

        raw_rows = []
        for i, image in enumerate(images):
            if use_stored_results and image.calc is not None:
                try:
                    stress = image.get_stress(voigt=False)
                except Exception:  # pylint: disable=broad-exception-caught
                    image.calc = self.calc
                    stress = image.get_stress(voigt=False)
            else:
                image.calc = self.calc
                stress = image.get_stress(voigt=False)

            area = np.linalg.norm(np.cross(image.get_cell()[0], image.get_cell()[1]))
            delta_x = -(area / burgers_vector_magnitude) * (
                (C6[5, 5] * stress[1, 2] + C6[0, 4] * stress[0, 1])
                / (C6[3, 3] * C6[5, 5] - C6[0, 4] ** 2)
            )
            delta_y = (area / burgers_vector_magnitude) * (
                ((C6[0, 0] - C6[0, 1]) * stress[0, 2] - C6[0, 4] * (stress[0, 0] - stress[1, 1]))
                / ((C6[0, 0] - C6[0, 1]) * C6[3, 3] - 2.0 * C6[0, 4] ** 2)
            )
            delta_x_list.append(delta_x)
            delta_y_list.append(delta_y)
            raw_rows.append(
                {
                    "image_index": i,
                    "area_A2": area,
                    "sigma_xx_GPa": stress[0, 0],
                    "sigma_yy_GPa": stress[1, 1],
                    "sigma_zz_GPa": stress[2, 2],
                    "sigma_xy_GPa": stress[0, 1],
                    "sigma_xz_GPa": stress[0, 2],
                    "sigma_yz_GPa": stress[1, 2],
                    "delta_x_A": delta_x,
                    "delta_y_A": delta_y,
                }
            )

        path_length = a0_eq * np.sqrt(6.0) / 3.0
        x_values = np.arange(0.0, path_length, path_length / len(delta_y_list))
        y_values = -(np.asarray(delta_y_list) - delta_y_list[0]) / 2.0

        min_y_idx = int(np.argmin(y_values))
        initial_point = np.array([x_values[0], y_values[0]])
        min_y_point = np.array([x_values[min_y_idx], y_values[min_y_idx]])
        dx, dy = min_y_point - initial_point
        angle_deg = float(np.degrees(np.arctan2(dy, dx)))

        profile = pd.DataFrame(
            {
                "x_A": x_values,
                "y_A": y_values,
                "delta_x_A": delta_x_list,
                "delta_y_A": delta_y_list,
            }
        )
        profile.attrs["angle_deg"] = angle_deg

        if save_csv:
            profile.to_csv(self.path(csv_name), index=False)
            pd.DataFrame(raw_rows).to_csv(self.path(stress_csv_name), index=False)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(x_values, y_values, "-o", label="Core trajectory")
        ax.plot(
            [initial_point[0], min_y_point[0]],
            [initial_point[1], min_y_point[1]],
            "r-",
            linewidth=2,
            label=f"Angle: {angle_deg:.2f}°",
        )
        ax.plot(initial_point[0], initial_point[1], "go", markersize=8, label="Initial point")
        ax.plot(min_y_point[0], min_y_point[1], "ro", markersize=8, label="Lowest y")
        ax.set_xlabel("Reaction coordinate x (Å)")
        ax.set_ylabel("Core displacement y (Å)")
        ax.set_title("Screw-core trajectory", fontsize=12)
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.path(figure_name), dpi=300)
        return fig, ax, profile
