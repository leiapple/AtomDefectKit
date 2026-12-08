"""Peierls-barrier NEB workflows for screw dislocations."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase import units
from ase.geometry import find_mic
from ase.io import read
from ase.mep import NEB
from matscipy.elasticity import rotate_elastic_constants

from atomdefectkit.data import reference_file
from atomdefectkit.materials import BCC_SCREW, ScrewDislocationGeometry
from atomdefectkit.units import EV_TO_MEV
from atomdefectkit.utils.optimizers import build_optimizer, normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow

logger = logging.getLogger(__name__)

#: A screw dislocation dipole cell holds two dislocations; barrier energies are
#: reported per dislocation.
DISLOCATIONS_PER_DIPOLE = 2


class PeierlsBarrier(CalculatorWorkflow):
    """Calculate a screw-dislocation Peierls barrier with a climbing-image NEB.

    Args:
        initial_config: Relaxed initial dislocation cell.
        final_config: Relaxed final cell with the core one Peierls valley away.
        calculator: ASE-compatible calculator.
        model_name: Model label used in plot legends and titles.
        n_images: Number of NEB images, endpoints included.
        optimizer: ASE optimizer label.
        working_dir: Base output directory; outputs go to ``screw_disloc/`` below it.
        geometry: Screw-dislocation geometry used for the core trajectory.
            Defaults to the BCC 1/2<111> screw.
        reference: Material id whose packaged DFT barrier is plotted for
            comparison. Defaults to the ``element`` passed to :meth:`plot_barrier`.
    """

    def __init__(
        self,
        initial_config,
        final_config,
        calculator=None,
        model_name="uMLFFs",
        n_images=16,
        optimizer="FIRE",
        working_dir=".",
        geometry: ScrewDislocationGeometry | None = None,
        reference: str | None = None,
        *,
        calc=None,
        Nreplica=None,
    ):
        if calc is not None:
            warnings.warn("'calc' is deprecated; use 'calculator'.", DeprecationWarning, stacklevel=2)
            calculator = calc if calculator is None else calculator
        if Nreplica is not None:
            warnings.warn("'Nreplica' is deprecated; use 'n_images'.", DeprecationWarning, stacklevel=2)
            n_images = Nreplica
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
        self.n_images = n_images
        self.calculator = calculator
        self.optimizer = normalize_optimizer_name(optimizer)
        self.geometry = geometry or BCC_SCREW
        self.reference = reference
        self.init_working_dir(working_dir, "screw_disloc")

    @property
    def Nreplica(self):  # noqa: N802 - kept for backward compatibility
        """Deprecated alias of ``n_images``."""
        return self.n_images

    def _reference_barrier_path(self, element: str | None = None) -> Path | None:
        """Return the packaged DFT Peierls barrier for ``self.reference`` or ``element``, if any."""
        return reference_file(self.reference or element, "peierls_barrier")

    def relax_initial_final(self, fmax=0.001, steps=10000):
        for label, config in [("initial", self.initial_config), ("final", self.final_config)]:
            relax(
                config,
                self.calculator,
                optimizer=self.optimizer,
                fmax=fmax,
                steps=steps,
                logfile=self.path(f"{label}_{self.optimizer.lower()}_relax.log"),
                cell_filter="frechet",
            )

        E_diff = self.final_config.get_potential_energy() - self.initial_config.get_potential_energy()
        if abs(E_diff) > 1e-3:
            logger.warning("Initial and final energies differ by %.2f meV", E_diff * EV_TO_MEV)
        return E_diff

    @staticmethod
    def _fix_pbc_issues(initial, final):
        pos_i = initial.get_positions()
        delta, _ = find_mic(final.get_positions() - pos_i, final.get_cell(), pbc=True)
        return pos_i + delta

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
            for ratio in np.linspace(0, 1, self.n_images)
        ]
        for image in images:
            image.calc = self.calculator

        neb = NEB(images, k=spring_constant, allow_shared_calculator=True, climb=True)
        optimizer = build_optimizer(
            neb,
            self.optimizer,
            logfile=self.path(f"neb_{self.optimizer.lower()}_relax.log"),
            trajectory=self.path("neb.traj"),
        )
        optimizer.run(fmax=fmax, steps=steps)
        return images

    def plot_barrier(
        self,
        element,
        trajectory="neb.traj",
        write_poscar=True,
        save_csv=True,
        compare_vasp=True,
        vasp_data_file=None,
    ):
        images = read(f"{self.path(trajectory)}@-{self.n_images}:")
        reaction_coords = np.linspace(0, 1, self.n_images)
        energies = []

        for i, image in enumerate(images):
            image.calc = self.calculator
            energies.append(image.get_potential_energy())
            if write_poscar:
                image.write(self.path(f"neb_{i}.poscar"))

        energies = np.array(energies)
        energies = EV_TO_MEV * (energies - min(energies)) / DISLOCATIONS_PER_DIPOLE

        if save_csv:
            df = pd.DataFrame({"Reaction_Coordinate": reaction_coords, "Energy_meV": energies})
            csv_path = self.path("peierls_barrier_data.csv")
            df.to_csv(csv_path, index=False)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(reaction_coords, energies, "-o", label=self.model_name)
        if compare_vasp:
            reference_data_file = Path(vasp_data_file) if vasp_data_file else self._reference_barrier_path(element)
            if reference_data_file is not None and reference_data_file.exists():
                reference_data = np.loadtxt(reference_data_file)
                reference_reaction_coords = reference_data[:, 1] / max(reference_data[:, 1])
                reference_energies = reference_data[:, 2] * EV_TO_MEV / DISLOCATIONS_PER_DIPOLE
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
        plt.close(fig)
        return fig, ax

    def plot_core_trajectory(
        self,
        Cij,
        a0_eq,
        trajectory="neb.traj",
        slip_plane=None,
        slip_direction=None,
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
                Defaults to ``self.geometry.slip_plane``.
            slip_direction: In-plane slip direction. Defaults to
                ``self.geometry.glide_direction``.
            save_csv: Whether to save the derived profile as a CSV file.
            csv_name: Output CSV filename saved inside ``working_dir``.
            figure_name: Output figure filename saved inside ``working_dir``.
            stress_csv_name: Output CSV containing raw stress and delta values.
            use_stored_results: When True, prefer the stored ``SinglePointCalculator``
                results carried by ``neb.traj`` images. By default this method
                follows the original reference workflow and recomputes the stresses
                with ``self.calculator``.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes, pandas.DataFrame]:
                Figure, axes, and tabulated trajectory data.
        """
        slip_plane = np.asarray(self.geometry.slip_plane if slip_plane is None else slip_plane, dtype=float)
        slip_direction = np.asarray(
            self.geometry.glide_direction if slip_direction is None else slip_direction, dtype=float
        )
        line_direction = np.cross(slip_plane, slip_direction)

        slip_plane /= np.linalg.norm(slip_plane)
        slip_direction /= np.linalg.norm(slip_direction)
        line_direction /= np.linalg.norm(line_direction)

        rotation = np.array([slip_direction, slip_plane, line_direction])
        C6 = rotate_elastic_constants(np.asarray(Cij, dtype=float), rotation) * units.GPa

        images = read(f"{self.path(trajectory)}@-{self.n_images}:")
        delta_x_list = []
        delta_y_list = []
        burgers_vector_magnitude = self.geometry.burgers_magnitude(a0_eq)

        raw_rows = []
        for i, image in enumerate(images):
            if use_stored_results and image.calc is not None:
                try:
                    stress = image.get_stress(voigt=False)
                except Exception:  # pylint: disable=broad-exception-caught
                    image.calc = self.calculator
                    stress = image.get_stress(voigt=False)
            else:
                image.calc = self.calculator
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

        path_length = self.geometry.peierls_distance(a0_eq)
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
        plt.close(fig)
        return fig, ax, profile


#: Backward-compatible name of :class:`PeierlsBarrier`.
BCCScrewDislocPeierlsBarrier = PeierlsBarrier
