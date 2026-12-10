"""``BasicProperties``: one object that holds a calculator and an output directory.

The calculations themselves live in :mod:`atomdefectkit.bulk`,
:mod:`atomdefectkit.point_defects`, :mod:`atomdefectkit.surfaces` and
:mod:`atomdefectkit.phonons`, and figures in :mod:`atomdefectkit.plotting`.
This class wraps them with the workflow's calculator and output directory, and
creates the stacking-fault, traction-separation and screw-dislocation workflows
with the same calculator.
"""

from __future__ import annotations

import warnings

import numpy as np

from atomdefectkit import bulk, phonons, plotting, point_defects, surfaces
from atomdefectkit.materials import BCC
from atomdefectkit.model_loader import load_model
from atomdefectkit.results import (
    FORMATION_ENERGY_SUFFIX,
    ElasticResult,
    PointDefectResult,
    SurfaceEnergyResult,
    write_json,
)
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.paths import CalculatorWorkflow

__all__ = ["BasicProperties"]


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
        # The CalculatorWorkflow setter wraps it for scalar energies.
        self.calculator = calculator if calculator is not None else load_model(
            model_name, model_parameters, device=device
        )

    # ------------------------------------------------------------------
    # Workflows that share this calculator
    # ------------------------------------------------------------------

    @renamed_kwargs(formula="material", info="label")
    def create_stacking_fault_workflow(
        self,
        atoms,
        material: str | None = None,
        label: str = plotting.DEFAULT_LABEL,
        optimizer: str = "FIRE",
        working_dir: str | None = None,
        **kwargs,
    ):
        """Create a :class:`~atomdefectkit.stacking_fault.StackingFaultWorkflow` with this calculator.

        Args:
            atoms: Reference structure used to build the faulted slab.
            material: Material name used in output filenames.
            label: Label stored on the returned curves.
            optimizer: Geometry optimizer label.
            working_dir: Output directory; defaults to ``self.working_dir``.
            **kwargs: Passed to the workflow.
        """
        from atomdefectkit.stacking_fault import StackingFaultWorkflow

        return StackingFaultWorkflow(
            atoms=atoms,
            calculator=self.calculator,
            material=material,
            label=label,
            optimizer=optimizer,
            working_dir=working_dir or self.working_dir,
            **kwargs,
        )

    @renamed_kwargs(surface_index="miller")
    def create_traction_separation_workflow(
        self,
        atoms,
        miller=None,
        repeat=(3, 3, 16),
        working_dir: str | None = None,
        optimizer: str = "FIRE",
        **kwargs,
    ):
        """Create a :class:`~atomdefectkit.traction_separation.TractionSeparationWorkflow` with this calculator.

        Args:
            atoms: Reference bulk or slab structure.
            miller: Optional surface Miller index such as ``(1, 0, 0)``.
            repeat: Supercell repetition counts along the slab directions.
            working_dir: Output directory; defaults to ``self.working_dir``.
            optimizer: Geometry optimizer label.
            **kwargs: Passed to the workflow, e.g. ``adsorbate``.
        """
        from atomdefectkit.traction_separation import TractionSeparationWorkflow

        return TractionSeparationWorkflow(
            atoms=atoms,
            calculator=self.calculator,
            miller=miller,
            repeat=repeat,
            working_dir=working_dir or self.working_dir,
            optimizer=optimizer,
            **kwargs,
        )

    @renamed_kwargs(element="material", elastic_constant="elastic_constants")
    def create_screw_dislocation_workflow(self, material, lattice_constant, elastic_constants, working_dir=None):
        """Create a :class:`~atomdefectkit.screw.ScrewDislocation` with this calculator.

        Args:
            material: :class:`~atomdefectkit.materials.Material`, registered
                material id, or element symbol (treated as BCC if unregistered).
            lattice_constant: Relaxed lattice constant in Angstrom.
            elastic_constants: 6x6 elastic constants in GPa.
            working_dir: Output directory; defaults to ``self.working_dir``.
        """
        from atomdefectkit.screw import ScrewDislocation

        return ScrewDislocation(
            material,
            lattice_constant=lattice_constant,
            elastic_constants=elastic_constants,
            calculator=self.calculator,
            working_dir=working_dir or self.working_dir,
        )

    # ------------------------------------------------------------------
    # Bulk
    # ------------------------------------------------------------------

    @renamed_kwargs(vol_range="scales")
    def calculate_equilibrium_a0_birch_murnaghan(self, atoms, scales=None):
        """Scan the cell size and fit the Birch-Murnaghan EOS.

        Args:
            atoms: Reference cell; not modified.
            scales: Linear scale factors applied to the cell vectors. Defaults to
                :data:`atomdefectkit.bulk.DEFAULT_EOS_SCALES`.

        Returns:
            tuple[np.ndarray, np.ndarray, float]: Volumes, energies and the
            equilibrium lattice constant. Use :func:`atomdefectkit.bulk.equation_of_state`
            for the full :class:`~atomdefectkit.results.EOSResult`.
        """
        eos = bulk.equation_of_state(atoms, self.calculator, scales=scales)
        return eos.volumes, eos.energies, eos.lattice_constant

    def calculate_equilibrium_a0_relax(self, atoms, fmax=0.01):
        """Relax the cell lengths with BFGS and return the first lattice parameter."""
        return bulk.relax_lattice_constant(atoms, self.calculator, fmax=fmax, logfile=self.path("relax_box.log"))

    def calculate_elastic_constants(self, structure, verbose=False, symmetry="cubic"):
        """Fit elastic constants and return the 6x6 matrix in GPa."""
        return bulk.elastic_constants(structure, self.calculator, symmetry=symmetry, verbose=verbose).cij

    # ------------------------------------------------------------------
    # Surfaces and point defects
    # ------------------------------------------------------------------

    @renamed_kwargs(miller_indices="miller")
    def calculate_surface_energy(
        self, structure, miller, vacuum=surfaces.DEFAULT_VACUUM, n_layers=surfaces.DEFAULT_N_LAYERS
    ):
        """Calculate a relaxed surface energy in J/m^2; see :func:`atomdefectkit.surfaces.surface_energy`."""
        return surfaces.surface_energy(
            structure, self.calculator, miller, vacuum=vacuum, n_layers=n_layers,
            logfile_prefix=self.path("surface"),
        )

    def calculate_vacancy_formation_energy(self, structure, supercell=(4, 4, 4), site_index=0):
        """Calculate the relaxed mono-vacancy formation energy in eV."""
        return point_defects.vacancy_formation_energy(
            structure, self.calculator, supercell=supercell, site_index=site_index,
            logfile_prefix=self.path("vacancy"),
        )

    @renamed_kwargs(inter_atom="species", interstitial_position="position", relax_flag="relax")
    def calculate_interstitial_formation_energy(
        self,
        structure,
        species,
        position,
        dumbbell=False,
        relax=True,
        supercell=(4, 4, 4),
        host_index=1,
    ):
        """Calculate a self- or foreign-interstitial formation energy in eV.

        See :func:`atomdefectkit.point_defects.interstitial_formation_energy`.
        """
        return point_defects.interstitial_formation_energy(
            structure,
            self.calculator,
            species,
            position,
            dumbbell=dumbbell,
            relax=relax,
            supercell=supercell,
            host_index=host_index,
            logfile_prefix=self.path("interstitial"),
        )

    # ------------------------------------------------------------------
    # Phonons
    # ------------------------------------------------------------------

    @renamed_kwargs(formula="material", labels_path="band_path")
    def calculate_phonon_dispersion(
        self,
        structure,
        special_points=None,
        band_path=None,
        material: str | None = None,
        title: str | None = None,
        supercell_matrix=None,
        primitive_matrix="auto",
        info: dict | None = None,
    ) -> str:
        """Calculate the phonon band structure and save its figure.

        Use :func:`atomdefectkit.phonons.phonon_band_structure` to get the band
        data without a figure.

        Args:
            structure: Primitive or conventional cell to compute phonons for.
            special_points: High-symmetry points; inferred by phonopy if None.
            band_path: Special-point labels of each band path segment.
            material: Name used in the figure file name. Defaults to the
                chemical formula of ``structure``.
            title: Figure title.
            supercell_matrix: Phonopy supercell matrix.
            primitive_matrix: Phonopy primitive matrix.
            info: Deprecated; pass ``title`` instead.

        Returns:
            str: Path to ``<material>_phonon_dispersion.png`` in ``working_dir``.
        """
        if info is not None:
            warnings.warn(
                "calculate_phonon_dispersion(info=...) is deprecated; pass title=...",
                DeprecationWarning,
                stacklevel=2,
            )
            title = title or info.get("title") or info.get("label")
        result = phonons.phonon_band_structure(
            structure,
            self.calculator,
            special_points=special_points,
            band_path=band_path,
            supercell_matrix=supercell_matrix,
            primitive_matrix=primitive_matrix,
        )
        material = material or structure.get_chemical_formula()
        return plotting.plot_phonon_dispersion(
            result,
            self.path(f"{material}_phonon_dispersion.png"),
            title=title,
        )

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    @renamed_kwargs(Cij="elastic_constants", miller_indices_list="millers")
    def save_properties(
        self,
        volumes,
        energies,
        elastic_constants,
        surface_energy,
        point_defects=None,
        millers=None,
        save_name="basic_properties.json",
        atoms_per_cell=2,
        volume_scale=None,
        energy_scale=None,
        **formation_energies,
    ) -> str:
        """Write basic-property results in the ``basic_properties.json`` schema.

        The schema is the one built by :func:`atomdefectkit.results.basic_properties_dict`.

        Args:
            volumes: Equation-of-state volumes of the cell in Angstrom^3.
            energies: Equation-of-state energies of the cell in eV.
            elastic_constants: 6x6 elastic constants in GPa.
            surface_energy: Surface energies in J/m^2, ordered like ``millers``.
            point_defects: Formation energies in eV keyed by defect name, e.g.
                ``{"vacancy": 2.5, "inter_111": 3.1}``.
            millers: Miller indices of ``surface_energy``. Defaults to the BCC surfaces.
            save_name: Output JSON filename inside ``self.working_dir``.
            atoms_per_cell: Atoms in the EOS cell; volumes and energies are saved
                per atom. The default of 2 is the conventional BCC cell.
            volume_scale: Divisor for ``volumes`` that overrides ``atoms_per_cell``.
            energy_scale: Divisor for ``energies`` that overrides ``atoms_per_cell``.
            **formation_energies: Formation energies passed as ``<name>_formation_energy=value``.

        Returns:
            str: Path to the saved JSON file.

        Raises:
            TypeError: If ``point_defects`` is not a mapping or a keyword does
                not end in ``_formation_energy``.
        """
        if point_defects is not None and not hasattr(point_defects, "items"):
            raise TypeError(
                "point_defects must be a mapping of defect name to formation energy; pass "
                "single defects as keywords, e.g. vacancy_formation_energy=2.5."
            )
        unexpected = [key for key in formation_energies if not key.endswith(FORMATION_ENERGY_SUFFIX)]
        if unexpected:
            raise TypeError(f"save_properties() got unexpected keyword argument(s): {', '.join(unexpected)}")
        millers = BCC.surfaces if millers is None else millers
        volume_scale = atoms_per_cell if volume_scale is None else volume_scale
        energy_scale = atoms_per_cell if energy_scale is None else energy_scale

        defects = PointDefectResult({**(point_defects or {}), **formation_energies})
        surfaces_ = SurfaceEnergyResult({tuple(miller): surface_energy[i] for i, miller in enumerate(millers)})
        data = {
            "volumes": (np.asarray(volumes) / volume_scale).tolist(),
            "energies": (np.asarray(energies) / energy_scale).tolist(),
            **ElasticResult(np.asarray(elastic_constants, dtype=float)).to_dict(),
            **surfaces_.to_dict(),
            **defects.to_dict(),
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
