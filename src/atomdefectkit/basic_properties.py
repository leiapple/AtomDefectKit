"""``BasicProperties``: one object that holds a calculator and an output directory.

The calculations themselves live in :mod:`atomdefectkit.bulk`,
:mod:`atomdefectkit.point_defects`, :mod:`atomdefectkit.surfaces` and
:mod:`atomdefectkit.phonons`, and figures in :mod:`atomdefectkit.plotting`.
This class wraps them with the workflow's calculator and output directory, and
creates the stacking-fault, traction-separation and screw-dislocation workflows
with the same calculator.
"""

from __future__ import annotations

import numpy as np

from atomdefectkit import bulk, phonons, plotting, point_defects, surfaces
from atomdefectkit.materials import BCC
from atomdefectkit.model_loader import load_model
from atomdefectkit.results import (
    FORMATION_ENERGY_SUFFIX,
    formation_energy_key,
    miller_key,
    write_json,
)
from atomdefectkit.utils.calculators import ensure_scalar_energy_calculator
from atomdefectkit.utils.optimizers import relax_two_stage
from atomdefectkit.utils.paths import CalculatorWorkflow

#: Default surfaces for ``save_properties``; the BCC prototype's surfaces.
DEFAULT_SURFACES = list(BCC.surfaces)

#: Point-defect keys and plot labels written by the BCC benchmark.
POINT_DEFECT_KEYS = list(plotting.POINT_DEFECT_LABELS.items())

point_defect_label = plotting.point_defect_label

__all__ = [
    "DEFAULT_SURFACES",
    "FORMATION_ENERGY_SUFFIX",
    "POINT_DEFECT_KEYS",
    "BasicProperties",
    "formation_energy_key",
    "point_defect_label",
]


class BasicProperties(CalculatorWorkflow):
    """Run bulk, surface, point-defect and phonon calculations with one ASE calculator."""

    def __init__(
        self,
        model_name: str | None = None,
        model_parameters: dict | None = None,
        device: str = "cuda",
        calculator=None,
        working_dir=".",
    ):
        """Initialize the workflow with either a registered model or a direct calculator.

        Args:
            model_name (str | None): Registered MLIP name. Required if ``calculator`` is not provided.
            model_parameters (dict | None): Parameters for the MLIP. Defaults to None.
            device (str): Device for the calculations, either "cpu" or "cuda". Defaults to "cuda".
            calculator: Existing ASE-compatible calculator. If provided, model loading is skipped.
            working_dir (str): Directory used for logs and saved output files.

        Raises:
            ValueError: If neither or both of model_name and calculator are provided.
        """
        if calculator is not None and model_name is not None:
            raise ValueError("Please provide either 'calculator' or 'model_name', not both.")
        if calculator is None and model_name is None:
            raise ValueError("Please provide either 'calculator' or 'model_name'.")

        self.device = device
        self.init_working_dir(working_dir)
        self.calculator = ensure_scalar_energy_calculator(
            calculator if calculator is not None else load_model(model_name, model_parameters, device=device)
        )

    def get_calculator(self):
        """Return the ASE calculator attached to this workflow."""
        return self.calculator

    # ------------------------------------------------------------------
    # Workflows that share this calculator
    # ------------------------------------------------------------------

    def create_stacking_fault_workflow(
        self,
        atoms,
        formula: str | None = None,
        info: str = "Calculated",
        optimizer: str = "FIRE",
        working_dir: str | None = None,
        **kwargs,
    ):
        """Create a :class:`~atomdefectkit.stacking_fault.StackingFaultWorkflow` with this calculator.

        Args:
            atoms: Reference structure used to build the faulted slab.
            formula: Optional chemical formula label used in output filenames.
            info: Label stored on the returned curves.
            optimizer: Geometry optimizer label.
            working_dir: Output directory; defaults to ``self.working_dir``.
            **kwargs: Passed to the workflow.
        """
        from atomdefectkit.stacking_fault import StackingFaultWorkflow

        return StackingFaultWorkflow(
            atoms=atoms,
            calculator=self.calculator,
            formula=formula,
            info=info,
            optimizer=optimizer,
            working_dir=working_dir or self.working_dir,
            **kwargs,
        )

    def create_traction_separation_workflow(
        self,
        atoms,
        surface_index=None,
        repeat=(3, 3, 16),
        working_dir: str | None = None,
        optimizer: str = "FIRE",
        **kwargs,
    ):
        """Create a :class:`~atomdefectkit.traction_separation.TractionSeparationWorkflow` with this calculator.

        Args:
            atoms: Reference bulk or slab structure.
            surface_index: Optional surface Miller index such as ``(1, 0, 0)``.
            repeat: Supercell repetition counts along the slab directions.
            working_dir: Output directory; defaults to ``self.working_dir``.
            optimizer: Geometry optimizer label.
            **kwargs: Passed to the workflow, e.g. ``adsorbate``.
        """
        from atomdefectkit.traction_separation import TractionSeparationWorkflow

        return TractionSeparationWorkflow(
            atoms=atoms,
            calculator=self.calculator,
            surface_index=surface_index,
            repeat=repeat,
            working_dir=working_dir or self.working_dir,
            optimizer=optimizer,
            **kwargs,
        )

    def create_screw_dislocation_workflow(self, element, lattice_constant, elastic_constant, working_dir=None):
        """Create a :class:`~atomdefectkit.screw.ScrewDislocation` with this calculator.

        Args:
            element: :class:`~atomdefectkit.materials.Material`, registered
                material id, or element symbol (treated as BCC if unregistered).
            lattice_constant: Relaxed lattice constant in Angstrom.
            elastic_constant: 6x6 elastic constants in GPa.
            working_dir: Output directory; defaults to ``self.working_dir``.
        """
        from atomdefectkit.screw import ScrewDislocation

        return ScrewDislocation(
            element,
            lattice_constant=lattice_constant,
            elastic_constant=elastic_constant,
            calculator=self.calculator,
            working_dir=working_dir or self.working_dir,
        )

    # ------------------------------------------------------------------
    # Bulk
    # ------------------------------------------------------------------

    birch_murnaghan_eos = staticmethod(bulk.birch_murnaghan_energy)

    @staticmethod
    def fit_birch_murnaghan(volumes, energies):
        """Fit the Birch-Murnaghan EOS; see :func:`atomdefectkit.bulk.fit_birch_murnaghan`."""
        return bulk.fit_birch_murnaghan(volumes, energies)

    def calculate_equilibrium_a0_birch_murnaghan(self, atoms, vol_range=None):
        """Scan the cell size and fit the Birch-Murnaghan EOS.

        Returns:
            tuple[np.ndarray, np.ndarray, float]: Volumes, energies and the
            equilibrium lattice constant. Use :func:`atomdefectkit.bulk.equation_of_state`
            for the full :class:`~atomdefectkit.results.EOSResult`.
        """
        eos = bulk.equation_of_state(atoms, self.calculator, scales=vol_range)
        return eos.volumes, eos.energies, eos.lattice_constant

    def calculate_equilibrium_a0_relax(self, atoms, fmax=0.01):
        """Relax the cell lengths with BFGS and return the first lattice parameter."""
        return bulk.relax_lattice_constant(atoms, self.calculator, fmax=fmax, logfile=self.path("relax_box.log"))

    def calculate_elastic_constants(self, structure, verbose=True, symmetry="cubic"):
        """Fit elastic constants and return the 6x6 matrix in GPa."""
        return bulk.elastic_constants(structure, self.calculator, symmetry=symmetry, verbose=verbose).cij

    # ------------------------------------------------------------------
    # Surfaces and point defects
    # ------------------------------------------------------------------

    def relax_fire_bfgs(self, structure, fmax_fire=0.01, fmax_bfgs=0.001, logfile="default"):
        """Relax atomic positions with FIRE, then BFGS; logs go to ``<logfile>_*_relax.log``."""
        return relax_two_stage(
            structure, self.calculator, fmax_fire=fmax_fire, fmax_bfgs=fmax_bfgs, logfile_prefix=self.path(logfile)
        )

    def calculate_surface_energy(self, structure, miller_indices, vacuum=10.0, n_layers=5):
        """Calculate a relaxed surface energy in J/m^2."""
        return surfaces.surface_energy(
            structure, self.calculator, miller_indices, vacuum=vacuum, n_layers=n_layers,
            logfile_prefix=self.path("default"),
        )

    def calculate_vacancy_formation_energy(self, structure, supercell=(4, 4, 4), site_index=0):
        """Calculate the relaxed mono-vacancy formation energy in eV."""
        return point_defects.vacancy_formation_energy(
            structure, self.calculator, supercell=supercell, site_index=site_index,
            logfile_prefix=self.path("default"),
        )

    def calculate_interstitial_formation_energy(
        self,
        structure,
        inter_atom,
        interstitial_position,
        dumbbell=False,
        relax_flag=True,
        supercell=(4, 4, 4),
        host_index=1,
    ):
        """Calculate a self- or foreign-interstitial formation energy in eV.

        See :func:`atomdefectkit.point_defects.interstitial_formation_energy`.
        """
        return point_defects.interstitial_formation_energy(
            structure,
            self.calculator,
            inter_atom,
            interstitial_position,
            dumbbell=dumbbell,
            relax=relax_flag,
            supercell=supercell,
            host_index=host_index,
            logfile_prefix=self.path("default"),
        )

    # ------------------------------------------------------------------
    # Phonons
    # ------------------------------------------------------------------

    def calculate_phonon_dispersion(
        self,
        structure,
        special_points=None,
        labels_path=None,
        formula: str | None = None,
        info: dict | None = None,
        supercell_matrix=None,
        primitive_matrix="auto",
    ) -> str:
        """Calculate the phonon band structure and save its figure.

        Use :func:`atomdefectkit.phonons.phonon_band_structure` to get the band
        data without a figure.

        Returns:
            str: Path to ``<formula>_phonon_dispersion.png`` in ``working_dir``.
        """
        result = phonons.phonon_band_structure(
            structure,
            self.calculator,
            special_points=special_points,
            labels_path=labels_path,
            supercell_matrix=supercell_matrix,
            primitive_matrix=primitive_matrix,
        )
        info = info or {}
        formula = formula or structure.get_chemical_formula()
        return plotting.plot_phonon_dispersion(
            result,
            self.path(f"{formula}_phonon_dispersion.png"),
            title=info.get("title") or info.get("label"),
        )

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def save_properties(
        self,
        volumes,
        energies,
        Cij,
        surface_energy,
        point_defects=None,
        miller_indices_list=None,
        save_name="basic_properties.json",
        atoms_per_cell=2,
        volume_scale=None,
        energy_scale=None,
        **formation_energies,
    ) -> str:
        """Write basic-property results in the ``basic_properties.json`` schema.

        Parameters
        ----------
        volumes, energies : array-like
            Equation-of-state volumes (Angstrom^3) and energies (eV) of the cell.
        Cij : array-like
            6x6 elastic constants in GPa.
        surface_energy : array-like
            Surface energies ordered by ``miller_indices_list``.
        point_defects : Mapping[str, float] | None
            Point-defect formation energies in eV keyed by defect name, e.g.
            ``{"vacancy": 2.5, "inter_111": 3.1}``.
        miller_indices_list : list[tuple[int, int, int]] | None
            Miller indices associated with ``surface_energy``.
        save_name : str
            Output JSON filename saved inside ``self.working_dir``.
        atoms_per_cell : int
            Atoms in the EOS cell. Volumes and energies are saved per atom.
            The default of 2 matches the conventional BCC cell.
        volume_scale, energy_scale : float | None
            Explicit divisors that override ``atoms_per_cell``.
        **formation_energies
            Formation energies passed as ``<name>_formation_energy=value``.

        Returns
        -------
        str
            Path to the saved JSON file.
        """
        if point_defects is not None and not hasattr(point_defects, "items"):
            raise TypeError(
                "point_defects must be a mapping of defect name to formation energy; pass "
                "single defects as keywords, e.g. vacancy_formation_energy=2.5."
            )
        unexpected = [key for key in formation_energies if not key.endswith(FORMATION_ENERGY_SUFFIX)]
        if unexpected:
            raise TypeError(f"save_properties() got unexpected keyword argument(s): {', '.join(unexpected)}")
        if miller_indices_list is None:
            miller_indices_list = DEFAULT_SURFACES
        volume_scale = atoms_per_cell if volume_scale is None else volume_scale
        energy_scale = atoms_per_cell if energy_scale is None else energy_scale

        defects = {formation_energy_key(name): value for name, value in (point_defects or {}).items()}
        defects.update(formation_energies)
        ordered = sorted(defects, key=lambda key: key != formation_energy_key("vacancy"))

        Cij = np.asarray(Cij, dtype=float)
        data = {
            "volumes": (np.asarray(volumes) / volume_scale).tolist(),
            "energies": (np.asarray(energies) / energy_scale).tolist(),
            "C11": float(Cij[0, 0]),
            "C12": float(Cij[0, 1]),
            "C44": float(Cij[3, 3]),
            "Cij": Cij.tolist(),
            "surface_energies": {
                miller_key(miller): float(surface_energy[i]) for i, miller in enumerate(miller_indices_list)
            },
            **{key: float(defects[key]) for key in ordered},
        }
        return write_json(self.path(save_name), data)

    def plot_summary(self, calculated_data, save_name="basic_properties.pdf", title=None) -> str:
        """Plot the saved basic properties: EOS, elastic constants, surfaces and point defects.

        To overlay other datasets, such as reference data, call
        :func:`atomdefectkit.plotting.plot_basic_properties` with a mapping of datasets.

        Args:
            calculated_data: ``basic_properties.json`` mapping or path.
            save_name: Output filename inside ``self.working_dir``.
            title: Optional figure title.

        Returns:
            str: Path to the saved figure.
        """
        return plotting.plot_basic_properties(calculated_data, self.path(save_name), title=title)
