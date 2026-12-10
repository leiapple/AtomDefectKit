"""Generalized stacking-fault workflow.

The returned curves are :class:`~atomdefectkit.results.StackingFaultCurve` objects.
"""

from __future__ import annotations

import os

import numpy as np
from ase.build.tools import cut, rotate
from ase.constraints import FixedLine, FixedPlane
from ase.io import write

from atomdefectkit.results import StackingFaultCurve
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2
from atomdefectkit.utils.optimizers import normalize_optimizer_name, relax
from atomdefectkit.utils.paths import CalculatorWorkflow


class StackingFaultWorkflow(CalculatorWorkflow):
    """Build and relax generalized stacking-fault slabs and return their energy curves."""

    def __init__(
        self,
        atoms,
        calculator,
        formula: str | None = None,
        info: str = "Calculated",
        optimizer: str = "FIRE",
        working_dir: str = ".",
    ) -> None:
        """Initialize the stacking-fault workflow.

        Args:
            atoms: Reference bulk or slab structure used to build the faulted slab.
            calculator: ASE-compatible calculator used for energies and relaxations.
            formula: Optional chemical formula label used in output filenames.
            info: Label stored on the returned :class:`StackingFaultCurve`.
            optimizer: Geometry optimizer to use. Supported values are ``FIRE``,
                ``BFGS``, and ``LBFGS``.
            working_dir: Directory where relaxation logs and XYZ trajectories are saved.

        Raises:
            ValueError: If ``optimizer`` is not one of the supported names.
        """
        self.atoms = atoms.copy()
        self.calculator = calculator
        self.formula = formula or self.atoms.get_chemical_formula()
        self.info = info
        self.optimizer = normalize_optimizer_name(optimizer)
        self.init_working_dir(working_dir)

    def _relax(self, atoms, fmax=0.01, steps=1000, logfile="stacking_fault_relax.log"):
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

    def calculate(
        self,
        a,
        b,
        miller,
        distance,
        layers=18,
        num_steps=10,
        fmax=0.01,
        steps=1000,
        write_xyz=True,
        fix_normal=False,
        initial_shift=(0.0, 0.0, 0.0),
    ) -> StackingFaultCurve:
        """Calculate a generalized stacking-fault energy curve.

        Parameters
        ----------
        a, b : sequence[float]
            In-plane slab vectors in scaled coordinates passed to ``ase.build.cut``.
        miller : sequence[int]
            Miller-index label used in filenames and summary output.
        distance : float
            Fractional translation distance applied along vector ``a``.
        layers : int
            Number of layers in the generated slab.
        num_steps : int
            Number of sliding increments along the reaction path.
        fmax : float
            Force threshold used during each relaxation.
        steps : int
            Maximum optimizer steps for each relaxation.
        write_xyz : bool
            Whether to write each relaxed shifted slab to an XYZ trajectory.
        fix_normal : bool
            If True, prevent atomic relaxation normal to the fault plane and
            allow in-plane relaxation. If False, retain the original behavior
            of allowing only normal relaxation.
        initial_shift : sequence[float]
            Initial fault translation in the oriented slab's Cartesian frame,
            in Angstrom. Energies remain relative to the unfaulted slab.

        Returns
        -------
        StackingFaultCurve
            Energies in J/m^2 relative to the unshifted slab against the
            normalized reaction coordinate, labelled with ``info``. Save it with
            :meth:`StackingFaultCurve.to_csv` and plot it with
            :func:`atomdefectkit.plotting.plot_stacking_fault`.
        """
        slab = cut(
            self.atoms.copy(),
            a,
            b,
            clength=None,
            origo=(0, 0, 0),
            nlayers=layers,
            extend=1.0,
            tolerance=0.01,
            maxatoms=None,
        )
        rotate(slab, a, (1, 0, 0), b, (0, 1, 0), center=(0, 0, 0))
        slab = self._relax(slab, fmax=fmax, steps=steps, logfile="stacking_fault_slab_relax.log")
        slab.center(vacuum=10.0, axis=2)

        box = slab.get_cell()
        area = np.linalg.norm(np.cross(box[0], box[1]))

        shift_distance = np.linalg.norm(np.asarray(a, dtype=float)) * distance
        initial_shift = np.asarray(initial_shift, dtype=float)
        if initial_shift.shape != (3,) or not np.all(np.isfinite(initial_shift)):
            raise ValueError("initial_shift must contain three finite Cartesian components.")
        shift_indices = [atom.index for atom in slab if atom.position[2] > 0.5 * slab.cell[2][2]]
        slide_step = shift_distance / num_steps

        miller_str = "-".join(map(str, miller))
        xyz_path = self.path(f"{self.formula}_{miller_str}_StackingFault.xyz")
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
                reference, fmax=fmax, steps=steps,
                logfile="stacking_fault_reference_relax.log",
            )
            reference_energy = EV_PER_A2_TO_J_PER_M2 * reference.get_potential_energy() / area
        for i in range(num_steps + 1):
            slab_shift = slab.copy()
            slab_shift.positions[shift_indices] += initial_shift + [slide_step * i, 0, 0]
            if fix_normal:
                self._constrain_normal(slab_shift)
            else:
                self._constrain_xy(slab_shift)
            slab_shift = self._relax(
                slab_shift,
                fmax=fmax,
                steps=steps,
                logfile=f"stacking_fault_step_{i}.log",
            )
            defect_energy = EV_PER_A2_TO_J_PER_M2 * slab_shift.get_potential_energy() / area
            energies.append(defect_energy)
            if write_xyz:
                write(xyz_path, self._strip_for_xyz(slab_shift), append=True)

        energies = np.asarray(energies)
        energies -= energies[0] if reference_energy is None else reference_energy
        coords = np.linspace(0, 1, len(energies))

        return StackingFaultCurve.from_arrays(coords, energies, label=self.info)


__all__ = ["StackingFaultCurve", "StackingFaultWorkflow"]
