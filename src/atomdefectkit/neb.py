"""Peierls-barrier NEB between two dislocation configurations, and the screw-core trajectory."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from ase import units
from ase.geometry import find_mic
from ase.io import read
from ase.mep import NEB
from matscipy.elasticity import rotate_elastic_constants

from atomdefectkit import plotting
from atomdefectkit.materials import BCC_SCREW, ScrewDislocationGeometry
from atomdefectkit.results import PeierlsBarrierResult
from atomdefectkit.units import EV_PER_A3_TO_GPA, EV_TO_MEV
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import build_optimizer, normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow

logger = logging.getLogger(__name__)

#: A screw dislocation dipole cell holds two dislocations; barrier energies are
#: reported per dislocation.
DISLOCATIONS_PER_DIPOLE = 2

#: Number of NEB images, endpoints included.
DEFAULT_N_IMAGES = 11

#: Model label used when none is given.
DEFAULT_MODEL_LABEL = "MLIP"


class PeierlsBarrier(CalculatorWorkflow):
    """Calculate a screw-dislocation Peierls barrier with a climbing-image NEB.

    Args:
        initial_config: Relaxed initial dislocation cell.
        final_config: Relaxed final cell with the core one Peierls valley away.
        calculator: ASE-compatible calculator.
        label: Model label stored on results and used in plot titles.
        n_images: Number of NEB images, endpoints included.
        optimizer: ASE optimizer label.
        working_dir: Base output directory; outputs go to ``output_subdir``
            (``screw_disloc/``) below it.
        geometry: Screw-dislocation geometry used for the core trajectory.
            Defaults to the BCC 1/2<111> screw.
        dislocation_count: Dislocations in the NEB cell; barrier energies are
            divided by it. Defaults to 2, for a dipole cell.
    """

    #: Subdirectory of ``working_dir`` that receives the outputs; empty for none.
    output_subdir = "screw_disloc"

    @renamed_kwargs(model_name="label")
    def __init__(
        self,
        initial_config,
        final_config,
        calculator=None,
        label=DEFAULT_MODEL_LABEL,
        n_images=DEFAULT_N_IMAGES,
        optimizer="FIRE",
        working_dir=".",
        geometry: ScrewDislocationGeometry | None = None,
        dislocation_count: int = DISLOCATIONS_PER_DIPOLE,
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
        self.label = label
        self.n_images = n_images
        self.calculator = calculator
        self.optimizer = normalize_optimizer_name(optimizer)
        self.geometry = geometry or BCC_SCREW
        if not isinstance(dislocation_count, (int, np.integer)) or dislocation_count < 1:
            raise ValueError("dislocation_count must be a positive integer.")
        self.dislocation_count = int(dislocation_count)
        self.init_working_dir(working_dir, *([self.output_subdir] if self.output_subdir else []))

    @renamed_kwargs(steps="max_steps")
    def relax_initial_final(self, fmax=0.001, max_steps=10000):
        """Relax both endpoints in place, cell included (Frechet cell filter).

        Logs go to ``initial_<optimizer>_relax.log`` and ``final_<optimizer>_relax.log``.

        Args:
            fmax: Force threshold in eV/Angstrom.
            max_steps: Maximum optimizer steps per endpoint.

        Returns:
            float: Final minus initial energy in eV. A warning is logged if it
            exceeds 1 meV, since equivalent Peierls valleys should be degenerate.
        """
        for name, config in [("initial", self.initial_config), ("final", self.final_config)]:
            relax(
                config,
                self.calculator,
                optimizer=self.optimizer,
                fmax=fmax,
                steps=max_steps,
                logfile=self.path(f"{name}_{self.optimizer.lower()}_relax.log"),
                cell_filter="frechet",
            )

        energy_difference = self.final_config.get_potential_energy() - self.initial_config.get_potential_energy()
        if abs(energy_difference) > 1e-3:
            logger.warning("Initial and final energies differ by %.2f meV", energy_difference * EV_TO_MEV)
        return energy_difference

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

    @renamed_kwargs(steps="max_steps")
    def run_neb(
        self,
        fmax=0.001,
        max_steps=10000,
        spring_constant=0.5,
        preserve_constraints=False,
        remove_translation=True,
        require_same_cell=False,
    ):
        """Run a climbing-image NEB between the two endpoints.

        Images are interpolated linearly after unwrapping periodic jumps. The
        optimizer log goes to ``neb_<optimizer>_relax.log`` and the images to
        ``neb.traj`` in ``working_dir``; read the barrier with :meth:`compute_barrier`.

        Args:
            fmax: Force threshold in eV/Angstrom.
            max_steps: Maximum optimizer steps.
            spring_constant: NEB spring constant in eV/Angstrom^2.
            preserve_constraints: Keep the endpoints' constraints on the images.
            remove_translation: Remove the mean displacement between the endpoints
                before interpolating.
            require_same_cell: Require identical endpoint cells. If False, the
                final cell is scaled to the initial one.

        Returns:
            list[ase.Atoms]: The relaxed NEB images.

        Raises:
            ValueError: If ``require_same_cell`` is True and the cells differ.
        """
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
        optimizer.run(fmax=fmax, steps=max_steps)
        return images

    def _read_images(self, trajectory="neb.traj"):
        """Return the last ``n_images`` images of the NEB trajectory."""
        return read(f"{self.path(trajectory)}@-{self.n_images}:")

    def compute_barrier(self, trajectory="neb.traj", write_poscar=False) -> PeierlsBarrierResult:
        """Evaluate the final NEB images and return the barrier in meV per dislocation.

        Args:
            trajectory: NEB trajectory filename relative to ``working_dir``.
            write_poscar: Write each image to ``neb_<i>.poscar``.

        Returns:
            PeierlsBarrierResult: Energies relative to the lowest image, divided
            by ``dislocation_count``, labelled with ``label``.
        """
        images = self._read_images(trajectory)
        energies = []
        for i, image in enumerate(images):
            image.calc = self.calculator
            energies.append(image.get_potential_energy())
            if write_poscar:
                image.write(self.path(f"neb_{i}.poscar"))
        energies = np.asarray(energies, dtype=float)
        return PeierlsBarrierResult(
            np.linspace(0.0, 1.0, len(images)),
            EV_TO_MEV * (energies - energies.min()) / self.dislocation_count,
            label=self.label,
        )

    @renamed_kwargs(element="material")
    def plot_barrier(
        self,
        material=None,
        trajectory="neb.traj",
        write_poscar=True,
        save_csv=True,
        csv_name="peierls_barrier.csv",
        figure_name="peierls_barrier.png",
    ) -> PeierlsBarrierResult:
        """Compute the barrier, save it as CSV and plot it.

        To overlay other barriers, such as reference data, call
        :func:`atomdefectkit.plotting.plot_peierls_barrier` with a mapping.

        Args:
            material: Material name used in the plot title.
            trajectory: NEB trajectory filename relative to ``working_dir``.
            write_poscar: Write each image to ``neb_<i>.poscar``.
            save_csv: Save ``reaction_coordinate,energy_meV_per_dislocation`` to ``csv_name``.
            csv_name: Output CSV filename inside ``working_dir``.
            figure_name: Output figure filename inside ``working_dir``.

        Returns:
            PeierlsBarrierResult: The computed barrier.
        """
        result = self.compute_barrier(trajectory, write_poscar=write_poscar)
        if save_csv:
            result.to_csv(self.path(csv_name))
        where = f" in {material}" if material else ""
        plotting.plot_peierls_barrier(
            result,
            self.path(figure_name),
            title=f"Peierls barrier{where} ({self.label} + {self.optimizer})",
        )
        return result

    @renamed_kwargs(Cij="elastic_constants", a0_eq="lattice_constant")
    def core_trajectory(
        self,
        elastic_constants,
        lattice_constant,
        trajectory="neb.traj",
        slip_plane=None,
        slip_direction=None,
        use_stored_results=False,
    ):
        """Extract the screw-core trajectory from NEB image stresses.

        Args:
            elastic_constants: 6x6 elastic constants in GPa (Voigt notation).
            lattice_constant: Equilibrium lattice constant in Angstrom.
            trajectory: NEB trajectory filename relative to ``working_dir``.
            slip_plane: Slip-plane normal used for the rotated elastic constants.
                Defaults to ``self.geometry.slip_plane``.
            slip_direction: In-plane slip direction. Defaults to
                ``self.geometry.glide_direction``.
            use_stored_results: When True, prefer the stored ``SinglePointCalculator``
                results carried by ``neb.traj`` images. By default the stresses
                are recomputed with ``self.calculator``.

        Returns:
            tuple[pandas.DataFrame, pandas.DataFrame]: The core trajectory
            (``x_A``, ``y_A``, ``delta_x_A``, ``delta_y_A``; the trajectory angle
            in ``attrs["angle_deg"]``) and the per-image stresses.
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
        C6 = rotate_elastic_constants(np.asarray(elastic_constants, dtype=float), rotation) * units.GPa

        images = self._read_images(trajectory)
        delta_x_list = []
        delta_y_list = []
        burgers_vector_magnitude = self.geometry.burgers_magnitude(lattice_constant)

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
                    # ASE stresses are in eV/Angstrom^3; report GPa as the column names say.
                    "sigma_xx_GPa": stress[0, 0] * EV_PER_A3_TO_GPA,
                    "sigma_yy_GPa": stress[1, 1] * EV_PER_A3_TO_GPA,
                    "sigma_zz_GPa": stress[2, 2] * EV_PER_A3_TO_GPA,
                    "sigma_xy_GPa": stress[0, 1] * EV_PER_A3_TO_GPA,
                    "sigma_xz_GPa": stress[0, 2] * EV_PER_A3_TO_GPA,
                    "sigma_yz_GPa": stress[1, 2] * EV_PER_A3_TO_GPA,
                    "delta_x_A": delta_x,
                    "delta_y_A": delta_y,
                }
            )

        path_length = self.geometry.peierls_distance(lattice_constant)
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

        return profile, pd.DataFrame(raw_rows)

    @renamed_kwargs(Cij="elastic_constants", a0_eq="lattice_constant")
    def plot_core_trajectory(
        self,
        elastic_constants,
        lattice_constant,
        trajectory="neb.traj",
        slip_plane=None,
        slip_direction=None,
        save_csv=True,
        csv_name="core_trajectory.csv",
        figure_name="core_trajectory.png",
        stress_csv_name="core_trajectory_stress.csv",
        use_stored_results=False,
    ):
        """Compute the screw-core trajectory, save it as CSV and plot it.

        Takes the arguments of :meth:`core_trajectory`, plus output names
        relative to ``working_dir``.

        Returns:
            pandas.DataFrame: The core trajectory.
        """
        profile, stresses = self.core_trajectory(
            elastic_constants, lattice_constant, trajectory=trajectory,
            slip_plane=slip_plane, slip_direction=slip_direction,
            use_stored_results=use_stored_results,
        )
        if save_csv:
            profile.to_csv(self.path(csv_name), index=False)
            stresses.to_csv(self.path(stress_csv_name), index=False)
        plotting.plot_core_trajectory(profile, self.path(figure_name))
        return profile
