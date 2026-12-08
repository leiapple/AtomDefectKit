"""End-to-end defect benchmark: run every workflow for one material and one calculator.

Everything structure-specific (interstitial sites, surfaces, slip systems,
phonon path, screw geometry) comes from the material's crystal prototype, see
:mod:`atomdefectkit.materials`. Steps the prototype does not define are skipped.

Use :func:`run_benchmark` from Python, or ``scripts/run_benchmark.py`` from the
command line. :func:`run_bcc_benchmark` keeps the element-symbol interface.
"""

from __future__ import annotations

import logging

import numpy as np

from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.data import miller_label, reference_file
from atomdefectkit.materials import (
    BCC,
    BCC_INITIAL_A0,
    BCC_PHONON,
    Material,
    bcc_material,
    resolve_material,
)
from atomdefectkit.utils.progress import progress

logger = logging.getLogger(__name__)

#: Benchmark steps, in the order they run.
ALL_STEPS = ("basic", "phonon", "stacking_fault", "traction_separation", "screw")

#: Default sliding increments per stacking-fault label.
DEFAULT_SF_NUM_STEPS = {"110": 20, "112": 40}
DEFAULT_SF_LAYERS = 24

# Backward-compatible names; the values now live in ``atomdefectkit.materials.bcc``.
BCC_INTERSTITIALS = {
    name: {"position": [list(p) for p in site.position] if site.dumbbell else list(site.position),
           "dumbbell": site.dumbbell}
    for name, site in BCC.interstitials.items()
}
BCC_SPECIAL_POINTS = dict(BCC_PHONON.special_points)
BCC_PHONON_PATH = BCC_PHONON.labels_path
BCC_STACKING_FAULTS = {
    label: {"a": slip.direction, "b": slip.transverse_direction, "miller": slip.plane, "layers": slip.layers}
    for label, slip in BCC.stacking_faults.items()
}
BCC_TS_SURFACES = list(BCC.traction_surfaces)

__all__ = [
    "ALL_STEPS",
    "BCC_INITIAL_A0",
    "run_basic_properties",
    "run_bcc_benchmark",
    "run_benchmark",
    "run_screw_dislocation",
]


def run_basic_properties(workflow: BasicProperties, material: Material | str, initial_a0: float | None = None) -> dict:
    """Run the EOS, elastic, point-defect and surface-energy steps and save them.

    Args:
        workflow: Workflow holding the calculator and output directory.
        material: Material, or a material id / BCC element symbol.
        initial_a0: Initial lattice-parameter guess in Angstrom. Defaults to
            ``material.initial_a0``.

    Returns:
        dict: ``atoms`` (equilibrium cell), ``a0``, ``cij`` and the saved JSON path.
    """
    material = resolve_material(material, initial_a0)
    prototype = material.prototype
    atoms = material.build()

    progress("Relaxing lattice constant")
    a0_relax = workflow.calculate_equilibrium_a0_relax(atoms.copy(), fmax=0.001)
    progress(f"Relaxed lattice constant: {a0_relax:.6f} A")
    progress("Fitting Birch-Murnaghan EOS")
    volumes, energies, a0 = workflow.calculate_equilibrium_a0_birch_murnaghan(
        atoms.copy(), vol_range=np.linspace(0.95, 1.05, 40)
    )
    progress(f"EOS lattice constant: {a0:.6f} A")
    if abs(a0_relax - a0) > 1e-4:
        logger.warning("Relaxed and EOS lattice constants differ by %.2e A", abs(a0_relax - a0))

    atoms = material.build(a0)
    progress("Calculating elastic constants")
    cij = workflow.calculate_elastic_constants(atoms.copy(), verbose=False, symmetry=prototype.elastic_symmetry)
    progress("Calculating vacancy formation energy")
    defects = {
        "vacancy": workflow.calculate_vacancy_formation_energy(atoms, supercell=prototype.defect_supercell)
    }

    if prototype.interstitials:
        progress("Calculating interstitial formation energies")
    for name, site in prototype.interstitials.items():
        defects[name] = workflow.calculate_interstitial_formation_energy(
            atoms.copy(),
            material.interstitial_species(site),
            site.cartesian(a0),
            dumbbell=site.dumbbell,
            host_index=site.host_index,
            supercell=prototype.defect_supercell,
        )

    progress("Calculating surface energies")
    surface_energy = np.zeros(len(prototype.surfaces))
    for i, miller in enumerate(prototype.surfaces):
        progress(f"Calculating surface energy for {miller}")
        surface_energy[i] = workflow.calculate_surface_energy(atoms, miller, vacuum=20, n_layers=8)

    progress("Saving basic properties")
    json_path = workflow.save_properties(
        volumes=volumes,
        energies=energies,
        Cij=cij,
        surface_energy=surface_energy,
        point_defects=defects,
        miller_indices_list=list(prototype.surfaces),
        save_name=f"{material.id}_basicProp.json",
        atoms_per_cell=len(atoms),
    )
    progress("Plotting basic-property comparison")
    workflow.plot_comparison(json_path, reference_file(material.reference_id, "basic_properties"))
    return {"atoms": atoms, "a0": a0, "cij": cij, "json_path": json_path}


def run_screw_dislocation(
    workflow: BasicProperties,
    material: Material | str,
    a0: float,
    cij,
    label: str,
    optimizer: str = "FIRE",
    n_images: int = 11,
    fmax: float = 0.005,
    spring_constant: float = 0.1,
):
    """Relax the screw dipole at two Peierls valleys, then run the NEB barrier.

    Args:
        workflow: Workflow holding the calculator and output directory.
        material: Material, or a material id / BCC element symbol.
        a0: Equilibrium lattice constant in Angstrom.
        cij: 6x6 elastic constants in GPa.
        label: Model label used in plot titles.
        optimizer: ASE optimizer label.
        n_images: Number of NEB images.
        fmax: Force threshold for relaxations and NEB.
        spring_constant: NEB spring constant.

    Returns:
        PeierlsBarrier | None: The NEB workflow, or ``None`` when the step is
        skipped (no screw geometry, or unstable elastic constants).
    """
    from atomdefectkit.neb import PeierlsBarrier

    material = resolve_material(material, a0)
    if material.prototype.screw is None:
        progress(f"Skipping screw-dislocation workflow: no screw geometry for {material.structure}")
        return None

    screw = workflow.create_screw_dislocation_workflow(material, lattice_constant=a0, elastic_constant=cij)
    try:
        endpoints = []
        # The final core sits one Peierls valley along x.
        for name, center in [("initial", np.zeros(3)), ("final", screw.peierls_offset())]:
            dislocation = screw.create_dislocation_object()
            progress(f"Relaxing {name} screw-dislocation dipole")
            base_system, disl_system = screw.relax_dislocation_dipole(
                dislocation,
                disloc_center=center,
                fmax=fmax,
                optimizer=optimizer,
                logfile=f"{name}_{optimizer.lower()}_dislocation_relax.log",
            )
            progress(f"Plotting {name} differential-displacement map")
            screw.plot_differential_displacement_map(
                dislocation, base_system, disl_system, filename=f"dd_plot_{name}.png"
            )
            endpoints.append(disl_system.dump("ase_Atoms"))
    except ValueError as exc:
        progress(f"Skipping screw-dislocation workflow: {exc}")
        return None

    progress("Running screw-dislocation NEB")
    neb = PeierlsBarrier(
        endpoints[0],
        endpoints[1],
        workflow.calculator,
        model_name=label,
        n_images=n_images,
        optimizer=optimizer,
        working_dir=workflow.working_dir,
        geometry=screw.geometry,
        reference=material.reference_id,
    )
    neb.relax_initial_final()
    neb.run_neb(fmax=fmax, spring_constant=spring_constant)
    neb.plot_barrier(element=material.id)
    neb.plot_core_trajectory(Cij=cij, a0_eq=a0)
    return neb


def run_benchmark(
    workflow: BasicProperties,
    material: Material | str,
    initial_a0: float | None = None,
    label: str = "Calculated",
    steps=ALL_STEPS,
    sf_num_steps: dict | None = None,
    ts_cell_optimizer: str = "FIRE",
) -> dict:
    """Run the full defect benchmark for one material.

    Args:
        workflow: ``BasicProperties`` workflow holding the calculator and output directory.
        material: :class:`~atomdefectkit.materials.Material` or a registered
            material id. An unregistered element symbol is treated as BCC.
        initial_a0: Initial lattice-parameter guess in Angstrom. Defaults to
            ``material.initial_a0``.
        label: Model label used in legends and titles.
        steps: Subset of ``ALL_STEPS`` to run. ``"basic"`` is always run because
            the other steps need its lattice and elastic constants.
        sf_num_steps: Sliding increments per stacking-fault label, merged over
            ``DEFAULT_SF_NUM_STEPS``; unlisted labels use 20.
        ts_cell_optimizer: Optimizer for the traction-separation cell relaxation.

    Returns:
        dict: Results of the basic-property step plus the outputs of the other steps.
    """
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise ValueError(f"Unknown benchmark steps: {sorted(unknown)}. Choose from {ALL_STEPS}.")
    material = resolve_material(material, initial_a0)
    prototype = material.prototype
    sf_num_steps = {**DEFAULT_SF_NUM_STEPS, **(sf_num_steps or {})}

    progress(
        f"Starting {label} benchmark for {material.id} ({material.structure}) "
        f"with initial a0={material.initial_a0} A"
    )
    results = run_basic_properties(workflow, material)
    atoms, a0, cij = results["atoms"], results["a0"], results["cij"]

    if "phonon" in steps:
        if prototype.phonon is None:
            progress(f"Skipping phonon dispersion: no phonon path for {material.structure}")
        else:
            progress("Calculating phonon dispersion")
            results["phonon_figure"] = workflow.calculate_phonon_dispersion(
                structure=atoms,
                special_points=prototype.phonon.special_points,
                labels_path=prototype.phonon.labels_path,
                supercell_matrix=prototype.phonon.supercell_matrix,
            )

    if "stacking_fault" in steps and prototype.stacking_faults:
        sf = workflow.create_stacking_fault_workflow(
            atoms=atoms.copy(),
            formula=material.id,
            info=label,
            optimizer="FIRE",
            working_dir=workflow.path("stacking_fault"),
            reference=material.reference_id,
        )
        results["stacking_fault"] = {}
        for sf_label, slip in prototype.stacking_faults.items():
            progress(f"Running stacking fault calculation for ({sf_label})")
            results["stacking_fault"][sf_label] = sf.stacking_fault(
                a=slip.direction,
                b=slip.transverse_direction,
                miller=slip.plane,
                distance=slip.translation_distance(a0),
                layers=slip.layers or DEFAULT_SF_LAYERS,
                num_steps=sf_num_steps.get(sf_label, 20),
                fmax=0.005,
                steps=1000,
                write_xyz=True,
            )

    if "traction_separation" in steps and prototype.traction_surfaces:
        results["traction_separation"] = {}
        for surface in prototype.traction_surfaces:
            label_hkl = miller_label(surface)
            progress(f"Running traction separation for ({label_hkl})")
            ts = workflow.create_traction_separation_workflow(
                atoms=atoms,
                surface_index=surface,
                repeat=(3, 3, 16),
                working_dir=workflow.path(f"ts_{label_hkl}"),
                reference=material.reference_id,
            )
            ts_results = ts.run_pure_separation(
                vacuum_values=np.linspace(0.0, 4.0, 40),
                write_xyz=True,
                cell_optimizer=ts_cell_optimizer,
            )
            ts.plot_pure_separation(ts_results)
            results["traction_separation"][label_hkl] = ts_results

    if "screw" in steps:
        progress("Creating screw-dislocation workflow")
        results["screw_neb"] = run_screw_dislocation(workflow, material, a0, cij, label)

    progress(f"{label} benchmark for {material.id} complete")
    return results


def run_bcc_benchmark(
    workflow: BasicProperties,
    element: str,
    initial_a0: float | None = None,
    label: str = "Calculated",
    steps=ALL_STEPS,
    sf_num_steps: dict | None = None,
    ts_cell_optimizer: str = "FIRE",
) -> dict:
    """Run the full benchmark for a BCC element; see :func:`run_benchmark`.

    Args:
        workflow: ``BasicProperties`` workflow holding the calculator and output directory.
        element: Element symbol. Registered BCC metals default to their packaged
            ``initial_a0``; other elements need ``initial_a0``.
        initial_a0: Initial lattice-parameter guess in Angstrom.
        label: Model label used in legends and titles.
        steps: Subset of ``ALL_STEPS`` to run.
        sf_num_steps: Sliding increments per stacking-fault plane, e.g. ``{"110": 20, "112": 40}``.
        ts_cell_optimizer: Optimizer for the traction-separation cell relaxation.
    """
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise ValueError(f"Unknown benchmark steps: {sorted(unknown)}. Choose from {ALL_STEPS}.")
    return run_benchmark(
        workflow,
        bcc_material(element, initial_a0),
        label=label,
        steps=steps,
        sf_num_steps=sf_num_steps,
        ts_cell_optimizer=ts_cell_optimizer,
    )
