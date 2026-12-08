"""End-to-end defect benchmark: run registered steps for one material and one calculator.

Everything structure-specific (interstitial sites, surfaces, slip systems,
phonon path, screw geometry) comes from the material's crystal prototype, see
:mod:`atomdefectkit.materials`. A step whose data the prototype does not define
is skipped. Steps are registered in :mod:`atomdefectkit.steps`; this module
registers the built-in ones:

==========================  ==========================================================
``basic``                   EOS, elastic constants, point defects, surface energies
``phonon``                  phonon band structure
``stacking_fault``          generalized stacking-fault curves (BCC and B2 gamma lines)
``traction_separation``     pure-metal traction-separation curves
``screw``                   screw-dislocation Peierls barrier and core trajectory
==========================  ==========================================================

Output layout in ``workflow.working_dir``::

    results.json                    summary of every step that ran
    basic_properties.json           same schema as the packaged DFT data
    phonon_bands.json
    stacking_fault_<plane>.csv      reaction_coordinate,energy_J_per_m2
    traction_separation_<hkl>.csv   separation,traction (Angstrom, GPa)
    peierls_barrier.csv             reaction_coordinate,energy_meV_per_dislocation
    core_trajectory.csv
    figures/                        model-only figures
    logs/                           optimizer logs of the basic step
    stacking_fault/ traction_separation/ screw_disloc/   per-step logs and trajectories

File names and columns match the packaged reference data, so comparing with DFT
is a separate post-processing step; see ``scripts/compare_with_dft.py``.

Use :func:`run_benchmark` from Python, or ``scripts/run_benchmark.py`` from the
command line.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping

import numpy as np

from atomdefectkit import bulk, phonons, plotting, point_defects, surfaces
from atomdefectkit.basic_properties import BasicProperties
from atomdefectkit.data import miller_label
from atomdefectkit.materials import (
    BCC,
    BCC_INITIAL_A0,
    BCC_PHONON,
    Material,
    bcc_material,
    resolve_material,
)
from atomdefectkit.results import basic_properties_dict, write_json
from atomdefectkit.steps import (
    BenchmarkContext,
    available_steps,
    get_step,
    register_step,
    resolve_steps,
)
from atomdefectkit.steps import step_options as merge_step_options
from atomdefectkit.utils.progress import progress

logger = logging.getLogger(__name__)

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

#: Default sliding increments per stacking-fault label.
DEFAULT_SF_NUM_STEPS = {"110": 20, "112": 40}
DEFAULT_SF_LAYERS = 24


def safe_label(label: str) -> str:
    """Return ``label`` as a file-name fragment, e.g. ``"{1-10}<111>" -> "1-10_111"``."""
    fragment = "".join(c if c.isalnum() or c == "-" else "_" for c in str(label))
    return "_".join(part for part in fragment.split("_") if part)


def _skipped(reason: str) -> dict:
    progress(f"Skipping: {reason}")
    return {"skipped": reason}


# ----------------------------------------------------------------------
# Built-in steps
# ----------------------------------------------------------------------


@register_step(
    "basic",
    options={
        "relax_fmax": 0.001,
        "eos_scales": (0.95, 1.05, 40),
        "surface_vacuum": 20.0,
        "surface_layers": 8,
    },
)
def basic_step(ctx: BenchmarkContext) -> dict:
    """Lattice constant, EOS, elastic constants, point defects and surface energies."""
    material, calculator, options = ctx.material, ctx.calculator, ctx.options
    prototype = material.prototype
    atoms = material.build()

    progress("Relaxing lattice constant")
    a0_relax = bulk.relax_lattice_constant(
        atoms.copy(), calculator, fmax=options["relax_fmax"], logfile=ctx.log_path("basic", "relax_box.log")
    )
    progress(f"Relaxed lattice constant: {a0_relax:.6f} A")
    progress("Fitting Birch-Murnaghan EOS")
    eos = bulk.equation_of_state(atoms.copy(), calculator, scales=np.linspace(*options["eos_scales"]))
    a0 = eos.lattice_constant
    progress(f"EOS lattice constant: {a0:.6f} A")
    if abs(a0_relax - a0) > 1e-4:
        logger.warning("Relaxed and EOS lattice constants differ by %.2e A", abs(a0_relax - a0))

    atoms = material.build(a0)
    progress("Calculating elastic constants")
    elastic = bulk.elastic_constants(atoms.copy(), calculator, symmetry=prototype.elastic_symmetry)
    progress("Calculating point-defect formation energies")
    defects = point_defects.point_defect_energies(
        material, atoms, calculator, lattice_constant=a0, logfile_prefix=ctx.log_path("basic", "point_defects")
    )
    progress("Calculating surface energies")
    surface = surfaces.surface_energies(
        atoms,
        calculator,
        prototype.surfaces,
        vacuum=options["surface_vacuum"],
        n_layers=options["surface_layers"],
        logfile_prefix=ctx.log_path("basic", "surfaces"),
    )

    data = basic_properties_dict(eos, elastic, defects, surface)
    write_json(ctx.path("basic_properties.json"), data)
    output = {
        "atoms": atoms,
        "a0": a0,
        "a0_relaxed": a0_relax,
        "cij": elastic.cij,
        "bulk_modulus_GPa": eos.bulk_modulus_gpa,
        "C11": data["C11"],
        "C12": data["C12"],
        "C44": data["C44"],
        "surface_energies": data["surface_energies"],
        "formation_energies": defects.to_dict(),
        "file": "basic_properties.json",
    }
    if ctx.plot:
        plotting.plot_basic_properties(
            data, ctx.figure_path("basic_properties.png"), title=f"{material.id} ({ctx.label})"
        )
        output["figure"] = "figures/basic_properties.png"
    return output


@register_step("phonon", requires=("basic",), options={"displacement": 0.01, "npoints": 51})
def phonon_step(ctx: BenchmarkContext) -> dict:
    """Phonon band structure along the prototype's band path."""
    path = ctx.material.prototype.phonon
    if path is None:
        return _skipped(f"no phonon path for {ctx.material.structure}")
    progress("Calculating phonon dispersion")
    result = phonons.phonon_band_structure(
        ctx.results["basic"]["atoms"],
        ctx.calculator,
        special_points=path.special_points,
        labels_path=path.labels_path,
        supercell_matrix=path.supercell_matrix,
        displacement=ctx.options["displacement"],
        npoints=ctx.options["npoints"],
    )
    result.to_json(ctx.path("phonon_bands.json"))
    output = {
        "file": "phonon_bands.json",
        "min_frequency_THz": float(min(np.min(f) for f in result.frequencies)),
        "max_frequency_THz": float(max(np.max(f) for f in result.frequencies)),
    }
    if ctx.plot:
        plotting.plot_phonon_dispersion(
            result, ctx.figure_path("phonon_dispersion.png"), title=f"{ctx.material.id} ({ctx.label})"
        )
        output["figure"] = "figures/phonon_dispersion.png"
    return output


@register_step(
    "stacking_fault",
    requires=("basic",),
    options={
        "num_steps": DEFAULT_SF_NUM_STEPS,
        "default_num_steps": 20,
        "layers": None,
        "fmax": 0.005,
        "max_steps": 1000,
        "optimizer": "FIRE",
        "fix_normal": False,
        "write_xyz": True,
    },
)
def stacking_fault_step(ctx: BenchmarkContext) -> dict:
    """Generalized stacking-fault curves for every slip system of the prototype."""
    slip_systems = ctx.material.prototype.stacking_faults
    if not slip_systems:
        return _skipped(f"no slip systems for {ctx.material.structure}")
    options = ctx.options
    num_steps = {**DEFAULT_SF_NUM_STEPS, **(options["num_steps"] or {})}
    a0 = ctx.results["basic"]["a0"]
    workflow = ctx.workflow.create_stacking_fault_workflow(
        atoms=ctx.results["basic"]["atoms"].copy(),
        formula=ctx.material.id,
        info=ctx.label,
        optimizer=options["optimizer"],
        working_dir=ctx.path("stacking_fault"),
    )
    output = {}
    for label, slip in slip_systems.items():
        progress(f"Running stacking fault calculation for ({label})")
        curve = workflow.calculate(
            a=slip.direction,
            b=slip.transverse_direction,
            miller=slip.plane,
            distance=slip.translation_distance(a0),
            layers=options["layers"] or slip.layers or DEFAULT_SF_LAYERS,
            num_steps=num_steps.get(label, options["default_num_steps"]),
            fmax=options["fmax"],
            steps=options["max_steps"],
            fix_normal=options["fix_normal"],
            write_xyz=options["write_xyz"],
        )
        name = f"stacking_fault_{safe_label(label)}"
        curve.to_csv(ctx.path(f"{name}.csv"))
        output[label] = {
            "file": f"{name}.csv",
            "plane": list(slip.plane),
            "direction": list(slip.direction),
            "unstable_fault_energy_J_per_m2": curve.unstable_fault_energy(),
            "reaction_coordinate": curve.displacements,
            "energies_J_per_m2": curve.energies,
        }
        if ctx.plot:
            plotting.plot_stacking_fault(
                curve, ctx.figure_path(f"{name}.png"), title=f"{ctx.material.id} {label} ({ctx.label})"
            )
            output[label]["figure"] = f"figures/{name}.png"
    return output


@register_step(
    "traction_separation",
    requires=("basic",),
    options={
        "max_separation": 4.0,
        "n_separations": 40,
        "repeat": (3, 3, 16),
        "optimizer": "FIRE",
        "cell_optimizer": "FIRE",
        "write_xyz": True,
    },
)
def traction_separation_step(ctx: BenchmarkContext) -> dict:
    """Pure-metal traction-separation curves for the prototype's traction surfaces."""
    surfaces_ = ctx.material.prototype.traction_surfaces
    if not surfaces_:
        return _skipped(f"no traction surfaces for {ctx.material.structure}")
    options = ctx.options
    output = {}
    for surface in surfaces_:
        hkl = miller_label(surface)
        progress(f"Running traction separation for ({hkl})")
        workflow = ctx.workflow.create_traction_separation_workflow(
            atoms=ctx.results["basic"]["atoms"],
            surface_index=surface,
            repeat=tuple(options["repeat"]),
            working_dir=ctx.path("traction_separation", hkl),
            optimizer=options["optimizer"],
        )
        results = workflow.run_pure_separation(
            vacuum_values=np.linspace(0.0, options["max_separation"], options["n_separations"]),
            write_xyz=options["write_xyz"],
            cell_optimizer=options["cell_optimizer"],
        )
        name = f"traction_separation_{hkl}"
        workflow.save_pure_separation(results, ctx.path(f"{name}.csv"))
        output[hkl] = {
            "file": f"{name}.csv",
            "sigma_max_GPa": results["sigma_max_GPa"],
            "surface_energy_J_m2": results["surface_energy_J_m2"],
            "separation": results["midpoint_separation"],
            "traction_GPa": results["traction"],
        }
        if ctx.plot:
            plotting.plot_traction_separation(
                (results["midpoint_separation"], results["traction"]),
                ctx.figure_path(f"{name}.png"),
                title=f"{ctx.material.id} ({hkl}) ({ctx.label})",
            )
            output[hkl]["figure"] = f"figures/{name}.png"
    return output


@register_step(
    "screw",
    requires=("basic",),
    options={"optimizer": "FIRE", "n_images": 11, "fmax": 0.005, "spring_constant": 0.1},
)
def screw_step(ctx: BenchmarkContext) -> dict:
    """Screw-dislocation Peierls barrier (NEB) and core trajectory."""
    from atomdefectkit.neb import PeierlsBarrier

    material = ctx.material
    if material.prototype.screw is None:
        return _skipped(f"no screw geometry for {material.structure}")
    basic = ctx.results["basic"]
    a0, cij = basic["a0"], basic["cij"]
    options = ctx.options
    optimizer = options["optimizer"]

    progress("Creating screw-dislocation workflow")
    screw = ctx.workflow.create_screw_dislocation_workflow(
        material, lattice_constant=a0, elastic_constant=cij, working_dir=ctx.working_dir
    )
    try:
        endpoints = []
        # The final core sits one Peierls valley along x.
        for name, center in [("initial", np.zeros(3)), ("final", screw.peierls_offset())]:
            dislocation = screw.create_dislocation_object()
            progress(f"Relaxing {name} screw-dislocation dipole")
            base_system, disl_system = screw.relax_dislocation_dipole(
                dislocation,
                disloc_center=center,
                fmax=options["fmax"],
                optimizer=optimizer,
                logfile=f"{name}_{optimizer.lower()}_dislocation_relax.log",
            )
            if ctx.plot:
                progress(f"Plotting {name} differential-displacement map")
                screw.plot_differential_displacement_map(
                    dislocation, base_system, disl_system, filename=f"dd_plot_{name}.png"
                )
            endpoints.append(disl_system.dump("ase_Atoms"))
    except ValueError as exc:
        return _skipped(str(exc))

    progress("Running screw-dislocation NEB")
    neb = PeierlsBarrier(
        endpoints[0],
        endpoints[1],
        ctx.calculator,
        model_name=ctx.label,
        n_images=options["n_images"],
        optimizer=optimizer,
        working_dir=ctx.working_dir,
        geometry=screw.geometry,
    )
    neb.relax_initial_final()
    neb.run_neb(fmax=options["fmax"], spring_constant=options["spring_constant"])

    barrier = neb.compute_barrier(write_poscar=True)
    barrier.to_csv(ctx.path("peierls_barrier.csv"))
    profile, stresses = neb.core_trajectory(cij, a0)
    profile.to_csv(ctx.path("core_trajectory.csv"), index=False)
    stresses.to_csv(neb.path("core_trajectory_stress.csv"), index=False)
    output = {
        "neb": neb,
        "file": "peierls_barrier.csv",
        "core_trajectory_file": "core_trajectory.csv",
        "barrier_meV": barrier.barrier_mev,
        "reaction_coordinate": barrier.reaction_coordinate,
        "energy_meV_per_dislocation": barrier.energy_mev,
        "core_trajectory_angle_deg": profile.attrs["angle_deg"],
    }
    if ctx.plot:
        plotting.plot_peierls_barrier(
            barrier, ctx.figure_path("peierls_barrier.png"), title=f"{material.id} Peierls barrier ({ctx.label})"
        )
        plotting.plot_core_trajectory(profile, ctx.figure_path("core_trajectory.png"))
        output["figure"] = "figures/peierls_barrier.png"
        output["core_trajectory_figure"] = "figures/core_trajectory.png"
    return output


#: Built-in benchmark steps, in the order they run.
ALL_STEPS = ("basic", "phonon", "stacking_fault", "traction_separation", "screw")


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------


_DROP = object()


def _summary(value):
    """Return the JSON-serializable part of a step result; other values (Atoms, workflows) are dropped."""
    if isinstance(value, Mapping):
        items = {str(key): _summary(item) for key, item in value.items()}
        return {key: item for key, item in items.items() if item is not _DROP}
    if isinstance(value, (list, tuple)):
        return [item for item in (_summary(v) for v in value) if item is not _DROP]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return _DROP


def run_benchmark(
    workflow: BasicProperties,
    material: Material | str,
    initial_a0: float | None = None,
    label: str = "Calculated",
    steps: Iterable[str] | None = None,
    step_options: Mapping[str, Mapping] | None = None,
    plot: bool = True,
    *,
    sf_num_steps: dict | None = None,
    ts_cell_optimizer: str | None = None,
) -> dict:
    """Run benchmark steps for one material and write their outputs.

    Args:
        workflow: ``BasicProperties`` workflow holding the calculator; outputs go
            to ``workflow.working_dir``.
        material: :class:`~atomdefectkit.materials.Material` or a registered
            material id. An unregistered element symbol is treated as BCC.
        initial_a0: Initial lattice-parameter guess in Angstrom. Defaults to
            ``material.initial_a0``.
        label: Model label stored in ``results.json`` and used in figure titles.
        steps: Steps to run; defaults to every registered step. Required steps
            (``basic`` for all built-in ones) are added automatically.
        step_options: Per-step option overrides, e.g.
            ``{"stacking_fault": {"num_steps": {"110": 50}}}``. See
            ``atomdefectkit.steps.get_step(name).options`` for the options and defaults.
        plot: Write model-only figures to ``figures/``.
        sf_num_steps: Shortcut for ``step_options["stacking_fault"]["num_steps"]``.
        ts_cell_optimizer: Shortcut for ``step_options["traction_separation"]["cell_optimizer"]``.

    Returns:
        dict: Each step's return value keyed by step name. ``results.json`` holds
        the JSON-serializable part of it.

    Raises:
        ValueError: For unknown steps or options, before any calculation runs.
    """
    material = resolve_material(material, initial_a0)
    order = resolve_steps(available_steps() if steps is None else list(steps))
    overrides = {name: dict(values) for name, values in (step_options or {}).items()}
    if sf_num_steps is not None:
        overrides.setdefault("stacking_fault", {})["num_steps"] = sf_num_steps
    if ts_cell_optimizer is not None:
        overrides.setdefault("traction_separation", {})["cell_optimizer"] = ts_cell_optimizer
    options = merge_step_options(order, overrides)

    progress(
        f"Starting {label} benchmark for {material.id} ({material.structure}) "
        f"with initial a0={material.initial_a0} A; steps: {', '.join(order)}"
    )
    ctx = BenchmarkContext(workflow=workflow, material=material, label=label, plot=plot)
    summary = {
        "material": material.id,
        "structure": material.structure,
        "species": list(material.species),
        "label": label,
        "steps": order,
        "step_options": _summary(options),
        "results": {},
    }
    results_path = ctx.path("results.json")
    for name in order:
        progress(f"Running step: {name}")
        ctx.options = options[name]
        ctx.results[name] = get_step(name).function(ctx) or {}
        summary["results"][name] = _summary(ctx.results[name])
        write_json(results_path, summary)

    progress(f"{label} benchmark for {material.id} complete; results in {results_path}")
    return ctx.results


def run_bcc_benchmark(
    workflow: BasicProperties,
    element: str,
    initial_a0: float | None = None,
    label: str = "Calculated",
    steps: Iterable[str] | None = None,
    step_options: Mapping[str, Mapping] | None = None,
    plot: bool = True,
    *,
    sf_num_steps: dict | None = None,
    ts_cell_optimizer: str | None = None,
) -> dict:
    """Run the benchmark for a BCC element; see :func:`run_benchmark`.

    Args:
        workflow: ``BasicProperties`` workflow holding the calculator and output directory.
        element: Element symbol. Registered BCC metals default to their packaged
            ``initial_a0``; other elements need ``initial_a0``.
        initial_a0: Initial lattice-parameter guess in Angstrom.
        label: Model label.
        steps: Steps to run; defaults to every registered step.
        step_options: Per-step option overrides.
        plot: Write model-only figures.
    """
    return run_benchmark(
        workflow,
        bcc_material(element, initial_a0),
        label=label,
        steps=steps,
        step_options=step_options,
        plot=plot,
        sf_num_steps=sf_num_steps,
        ts_cell_optimizer=ts_cell_optimizer,
    )


__all__ = [
    "ALL_STEPS",
    "BCC_INITIAL_A0",
    "run_bcc_benchmark",
    "run_benchmark",
    "safe_label",
]
