"""Generalized stacking-fault workflow.

The returned curves are :class:`~atomdefectkit.results.StackingFaultCurve` objects.
"""

from __future__ import annotations

import os

import numpy as np
from ase.build.tools import cut, rotate
from ase.constraints import FixedLine, FixedPlane
from ase.io import write

from atomdefectkit.materials import SlipSystem
from atomdefectkit.plotting import DEFAULT_LABEL
from atomdefectkit.results import StackingFaultCurve
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow, safe_label

#: Slab layers used when neither the call nor the slip system sets them.
DEFAULT_N_LAYERS = 24

#: Sliding increments along the path when neither the call nor the slip system sets them.
DEFAULT_N_POINTS = 20

#: Maximum optimizer steps per relaxation.
DEFAULT_MAX_STEPS = 1000


class StackingFaultWorkflow(CalculatorWorkflow):
    """Build and relax generalized stacking-fault slabs and return their energy curves."""

    @renamed_kwargs(formula="material", info="label")
    def __init__(
        self,
        atoms,
        calculator,
        material: str | None = None,
        label: str = DEFAULT_LABEL,
        optimizer: str = "FIRE",
        working_dir: str = ".",
    ) -> None:
        """Initialize the stacking-fault workflow.

        Args:
            atoms: Reference bulk or slab structure used to build the faulted slab.
            calculator: ASE-compatible calculator used for energies and relaxations.
            material: Material name used in output filenames. Defaults to the
                chemical formula of ``atoms``.
            label: Label stored on the returned :class:`StackingFaultCurve`.
            optimizer: Geometry optimizer to use. Supported values are ``FIRE``,
                ``BFGS``, and ``LBFGS``.
            working_dir: Directory where relaxation logs and XYZ trajectories are saved.

        Raises:
            ValueError: If ``optimizer`` is not one of the supported names.
        """
        self.atoms = atoms.copy()
        self.calculator = calculator
        self.material = material or self.atoms.get_chemical_formula()
        self.label = label
        self.optimizer = normalize_optimizer_name(optimizer)
        self.init_working_dir(working_dir)

    def _relax(self, atoms, fmax=0.01, steps=DEFAULT_MAX_STEPS, logfile="stacking_fault_relax.log"):
        """Relax a structure with the workflow calculator and optimizer.

        Args:
            atoms: Structure to relax.
            fmax: Force convergence threshold in eV/Angstrom.
            steps: Maximum number of optimizer steps.
            logfile: Optimizer logfile name saved in ``working_dir``.

        Returns:
            ase.Atoms: Relaxed structure.
        """
        return relax(
            atoms,
            self.calculator,
            optimizer=self.optimizer,
            fmax=fmax,
            steps=steps,
            logfile=self.path(logfile),
        )

    @staticmethod
    def _constrain_xy(atoms):
        """Constrain all atoms to move only along the z direction.

        Args:
            atoms: Structure to constrain in place.
        """
        atoms.set_constraint(FixedLine(indices=list(range(len(atoms))), direction=[0.0, 0.0, 1.0]))

    @staticmethod
    def _strip_for_xyz(atoms):
        """Return a clean copy suitable for XYZ or EXTXYZ trajectory output.

        Args:
            atoms: Structure to serialize.

        Returns:
            ase.Atoms: Copy without calculator or constraint state attached.
        """
        clean = atoms.copy()
        clean.calc = None
        clean.constraints = []
        return clean

    @staticmethod
    def _constrain_normal(atoms):
        """Prevent motion normal to the oriented fault plane.

        The slab builder rotates the fault-plane normal onto Cartesian z, so a
        ``FixedPlane`` constraint with a z normal permits relaxation only in
        the fault plane.
        """
        atoms.set_constraint(
            FixedPlane(
                indices=list(range(len(atoms))),
                direction=[0.0, 0.0, 1.0],
            )
        )

    @renamed_kwargs(
        a="direction",
        b="transverse_direction",
        miller="plane",
        distance="translation",
        layers="n_layers",
        num_steps="n_points",
        steps="max_steps",
    )
    def calculate(
        self,
        direction,
        transverse_direction,
        plane,
        translation,
        n_layers=DEFAULT_N_LAYERS,
        n_points=DEFAULT_N_POINTS,
        fmax=0.01,
        max_steps=DEFAULT_MAX_STEPS,
        write_xyz=True,
        fix_normal=False,
        initial_shift=(0.0, 0.0, 0.0),
    ) -> StackingFaultCurve:
        """Calculate a generalized stacking-fault energy curve.

        :meth:`calculate_slip_system` fills the first four arguments from a
        :class:`~atomdefectkit.materials.SlipSystem`.

        Args:
            direction: Slip direction; the first in-plane slab vector passed to
                ``ase.build.cut``, in scaled coordinates.
            transverse_direction: Second in-plane slab vector.
            plane: Slip-plane Miller index; used only in the trajectory file name.
            translation: Scalar multiplying ``direction``: the total slip is
                ``|direction| * translation`` Angstrom, e.g. ``a0 / 2`` for a
                1/2<111> translation along ``(1, 1, 1)``.
            n_layers: Number of layers in the slab.
            n_points: Number of sliding increments along the path; the curve
                has ``n_points + 1`` points.
            fmax: Force threshold for each relaxation in eV/Angstrom.
            max_steps: Maximum optimizer steps for each relaxation.
            write_xyz: Write each relaxed shifted slab to an XYZ trajectory.
            fix_normal: If True, atoms relax only within the fault plane. If
                False, atoms relax only normal to the fault plane.
            initial_shift: Initial fault translation in the oriented slab's
                Cartesian frame, in Angstrom. Energies remain relative to the
                unfaulted slab.

        Returns:
            StackingFaultCurve: Energies in J/m^2 relative to the unshifted slab
            against the normalized reaction coordinate, labelled with ``label``.
            Save it with :meth:`StackingFaultCurve.to_csv` and plot it with
            :func:`atomdefectkit.plotting.plot_stacking_fault`.
        """
        slab = cut(
            self.atoms.copy(),
            direction,
            transverse_direction,
            clength=None,
            origo=(0, 0, 0),
            nlayers=n_layers,
            extend=1.0,
            tolerance=0.01,
            maxatoms=None,
        )
        rotate(slab, direction, (1, 0, 0), transverse_direction, (0, 1, 0), center=(0, 0, 0))
        slab = self._relax(slab, fmax=fmax, steps=max_steps, logfile="stacking_fault_slab_relax.log")
        slab.center(vacuum=10.0, axis=2)

        box = slab.get_cell()
        area = np.linalg.norm(np.cross(box[0], box[1]))

        shift_distance = np.linalg.norm(np.asarray(direction, dtype=float)) * translation
        initial_shift = np.asarray(initial_shift, dtype=float)
        if initial_shift.shape != (3,) or not np.all(np.isfinite(initial_shift)):
            raise ValueError("initial_shift must contain three finite Cartesian components.")
        shift_indices = [atom.index for atom in slab if atom.position[2] > 0.5 * slab.cell[2][2]]
        slide_step = shift_distance / n_points

        plane_label = "-".join(map(str, plane))
        xyz_path = self.path(f"stacking_fault_{safe_label(self.material)}_{plane_label}.xyz")
        if write_xyz and os.path.exists(xyz_path):
            os.remove(xyz_path)

        energies = []
        reference_energy = None
        if np.any(initial_shift):
            reference = slab.copy()
            if fix_normal:
                self._constrain_normal(reference)
            else:
                self._constrain_xy(reference)
            reference = self._relax(
                reference, fmax=fmax, steps=max_steps,
                logfile="stacking_fault_reference_relax.log",
            )
            reference_energy = EV_PER_A2_TO_J_PER_M2 * reference.get_potential_energy() / area
        for i in range(n_points + 1):
            slab_shift = slab.copy()
            slab_shift.positions[shift_indices] += initial_shift + np.array([slide_step * i, 0.0, 0.0])
            if fix_normal:
                self._constrain_normal(slab_shift)
            else:
                self._constrain_xy(slab_shift)
            slab_shift = self._relax(
                slab_shift,
                fmax=fmax,
                steps=max_steps,
                logfile=f"stacking_fault_step_{i}.log",
            )
            defect_energy = EV_PER_A2_TO_J_PER_M2 * slab_shift.get_potential_energy() / area
            energies.append(defect_energy)
            if write_xyz:
                write(xyz_path, self._strip_for_xyz(slab_shift), append=True)

        energies = np.asarray(energies)
        energies -= energies[0] if reference_energy is None else reference_energy
        coords = np.linspace(0, 1, len(energies))

        return StackingFaultCurve.from_arrays(coords, energies, label=self.label)

    def calculate_slip_system(
        self,
        slip: SlipSystem,
        lattice_constant: float,
        *,
        n_layers: int | None = None,
        n_points: int | None = None,
        **kwargs,
    ) -> StackingFaultCurve:
        """Calculate the stacking-fault curve of a slip system.

        Args:
            slip: Slip system; its ``layers`` and ``n_points`` are the defaults.
            lattice_constant: Lattice constant in Angstrom.
            n_layers: Slab layers. Defaults to ``slip.layers``, then
                :data:`DEFAULT_N_LAYERS`.
            n_points: Sliding increments. Defaults to ``slip.n_points``, then
                :data:`DEFAULT_N_POINTS`.
            **kwargs: Passed to :meth:`calculate`, e.g. ``fmax`` or ``initial_shift``.

        Returns:
            StackingFaultCurve: See :meth:`calculate`.
        """
        return self.calculate(
            slip.direction,
            slip.transverse_direction,
            slip.plane,
            slip.translation_distance(lattice_constant),
            n_layers=n_layers or slip.layers or DEFAULT_N_LAYERS,
            n_points=n_points or slip.n_points or DEFAULT_N_POINTS,
            **kwargs,
        )


__all__ = ["StackingFaultCurve", "StackingFaultWorkflow"]
