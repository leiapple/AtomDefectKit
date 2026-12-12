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
from collections.abc import Iterable, Mapping

import numpy as np
from ase.calculators.calculator import Calculator

from atomdefectkit import bulk, phonons, plotting, point_defects, stacking_fault, surfaces
from atomdefectkit.data import miller_file_label
from atomdefectkit.materials import Material, resolve_material
from atomdefectkit.neb import DEFAULT_N_IMAGES, PeierlsBarrier
from atomdefectkit.results import basic_properties_dict, to_jsonable, write_json
from atomdefectkit.screw import ScrewDislocation
from atomdefectkit.steps import (
    BenchmarkContext,
    available_steps,
    get_step,
    merged_step_options,
    register_step,
    resolve_steps,
)
from atomdefectkit.traction_separation import TractionSeparationWorkflow
from atomdefectkit.utils.calculators import ensure_scalar_energy_calculator
from atomdefectkit.utils.deprecation import renamed_kwargs
from atomdefectkit.utils.paths import ensure_working_dir, safe_label
from atomdefectkit.utils.progress import progress

logger = logging.getLogger(__name__)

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
        "eos_scales": bulk.DEFAULT_EOS_SCALE_RANGE,
        "surface_vacuum": surfaces.DEFAULT_VACUUM,
        "surface_layers": surfaces.DEFAULT_N_LAYERS,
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


@register_step(
    "phonon",
    requires=("basic",),
    options={"displacement": 0.01, "n_points": 51},
    renamed_options={"npoints": "n_points"},
)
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
        band_path=path.path,
        supercell_matrix=path.supercell_matrix,
        displacement=ctx.options["displacement"],
        n_points=ctx.options["n_points"],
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
        "n_points": {},
        "default_n_points": stacking_fault.DEFAULT_N_POINTS,
        "n_layers": None,
        "fmax": 0.005,
        "max_steps": stacking_fault.DEFAULT_MAX_STEPS,
        "optimizer": "FIRE",
        "fix_normal": False,
        "write_xyz": True,
    },
    renamed_options={"num_steps": "n_points", "default_num_steps": "default_n_points", "layers": "n_layers"},
)
def stacking_fault_step(ctx: BenchmarkContext) -> dict:
    """Generalized stacking-fault curves for every slip system of the prototype.

    Options ``n_points`` (per slip-system label) and ``n_layers`` override the
    slip system's own ``n_points`` and ``layers``.
    """
    slip_systems = ctx.material.prototype.stacking_faults
    if not slip_systems:
        return _skipped(f"no slip systems for {ctx.material.structure}")
    options = ctx.options
    n_points = options["n_points"] or {}
    a0 = ctx.results["basic"]["a0"]
    workflow = stacking_fault.StackingFaultWorkflow(
        atoms=ctx.results["basic"]["atoms"].copy(),
        calculator=ctx.calculator,
        material=ctx.material.id,
        label=ctx.label,
        optimizer=options["optimizer"],
        working_dir=ctx.path("stacking_fault"),
    )
    output = {}
    for label, slip in slip_systems.items():
        progress(f"Running stacking fault calculation for ({label})")
        curve = workflow.calculate_slip_system(
            slip,
            a0,
            n_layers=options["n_layers"],
            n_points=n_points.get(label) or slip.n_points or options["default_n_points"],
            fmax=options["fmax"],
            max_steps=options["max_steps"],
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
            "reaction_coordinate": curve.reaction_coordinate,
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
        hkl = miller_file_label(surface)
        progress(f"Running traction separation for ({hkl})")
        workflow = TractionSeparationWorkflow(
            atoms=ctx.results["basic"]["atoms"],
            calculator=ctx.calculator,
            miller=surface,
            repeat=tuple(options["repeat"]),
            working_dir=ctx.path("traction_separation", hkl),
            optimizer=options["optimizer"],
        )
        results = workflow.run_pure_separation(
            separations=np.linspace(0.0, options["max_separation"], options["n_separations"]),
            write_xyz=options["write_xyz"],
            cell_optimizer=options["cell_optimizer"],
        )
        name = f"traction_separation_{hkl}"
        results.to_csv(ctx.path(f"{name}.csv"))
        output[hkl] = {"file": f"{name}.csv", **results.to_dict()}
        if ctx.plot:
            plotting.plot_traction_separation(
                (results.midpoint_separations, results.tractions),
                ctx.figure_path(f"{name}.png"),
                title=f"{ctx.material.id} ({hkl}) ({ctx.label})",
            )
            output[hkl]["figure"] = f"figures/{name}.png"
    return output


@register_step(
    "screw",
    requires=("basic",),
    options={"optimizer": "FIRE", "n_images": DEFAULT_N_IMAGES, "fmax": 0.005, "spring_constant": 0.1},
)
def screw_step(ctx: BenchmarkContext) -> dict:
    """Screw-dislocation Peierls barrier (NEB) and core trajectory."""
    material = ctx.material
    if material.prototype.screw is None:
        return _skipped(f"no screw geometry for {material.structure}")
    basic = ctx.results["basic"]
    a0, cij = basic["a0"], basic["cij"]
    options = ctx.options
    optimizer = options["optimizer"]

    progress("Creating screw-dislocation workflow")
    try:
        # Raises for mechanically unstable elastic constants, e.g. a negative C44.
        screw = ScrewDislocation(
            material, lattice_constant=a0, elastic_constants=cij, calculator=ctx.calculator,
            working_dir=ctx.working_dir,
        )
        endpoints = []
        # The final core sits one Peierls valley along x.
        for name, center in [("initial", np.zeros(3)), ("final", screw.peierls_offset())]:
            dislocation = screw.create_dislocation_object()
            progress(f"Relaxing {name} screw-dislocation dipole")
            base_system, disl_system = screw.relax_dislocation_dipole(
                dislocation,
                center=center,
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
        label=ctx.label,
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
        "energy_meV_per_dislocation": barrier.energies_mev,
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


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------


@renamed_kwargs(workflow="calculator")
def run_benchmark(
    calculator,
    material: Material | str,
    initial_a0: float | None = None,
    label: str = plotting.DEFAULT_LABEL,
    steps: Iterable[str] | None = None,
    step_options: Mapping[str, Mapping] | None = None,
    plot: bool = True,
    working_dir: str | None = None,
) -> dict:
    """Run benchmark steps for one material and write their outputs.

    Args:
        calculator: ASE calculator, or a workflow such as
            :class:`~atomdefectkit.basic_properties.BasicProperties` that holds
            one in ``.calculator``; outputs then default to its ``working_dir``.
        material: :class:`~atomdefectkit.materials.Material` or a registered
            material id. An unregistered element symbol is treated as BCC.
        initial_a0: Initial lattice-parameter guess in Angstrom. Defaults to
            ``material.initial_a0``.
        label: Model label stored in ``results.json`` and used in figure titles.
        steps: Steps to run; defaults to every registered step. Required steps
            (``basic`` for all built-in ones) are added automatically.
        step_options: Per-step option overrides, e.g.
            ``{"stacking_fault": {"n_points": {"110": 50}}}``. See
            ``atomdefectkit.steps.get_step(name).options`` for the options and defaults.
        plot: Write model-only figures to ``figures/``.
        working_dir: Output directory. Defaults to the workflow's
            ``working_dir``, or the current directory for a bare calculator.

    Returns:
        dict: Each step's return value keyed by step name. ``results.json`` holds
        the JSON-serializable part of it.

    Raises:
        ValueError: For unknown steps or options, before any calculation runs.
    """
    material = resolve_material(material, initial_a0)
    order = resolve_steps(available_steps() if steps is None else list(steps))
    overrides = {name: dict(values) for name, values in (step_options or {}).items()}
    options = merged_step_options(order, overrides)

    progress(
        f"Starting {label} benchmark for {material.id} ({material.structure}) "
        f"with initial a0={material.initial_a0} A; steps: {', '.join(order)}"
    )
    workflow = None
    if not isinstance(calculator, Calculator) and hasattr(calculator, "calculator"):
        workflow, calculator = calculator, calculator.calculator
        working_dir = working_dir or workflow.working_dir
    working_dir = ensure_working_dir(working_dir or ".")
    ctx = BenchmarkContext(
        calculator=ensure_scalar_energy_calculator(calculator),
        working_dir=working_dir,
        material=material,
        label=label,
        plot=plot,
        workflow=workflow,
    )
    summary = {
        "material": material.id,
        "structure": material.structure,
        "species": list(material.species),
        "label": label,
        "steps": order,
        "step_options": to_jsonable(options),
        "results": {},
    }
    results_path = ctx.path("results.json")
    for name in order:
        progress(f"Running step: {name}")
        ctx.options = options[name]
        ctx.results[name] = get_step(name).function(ctx) or {}
        summary["results"][name] = to_jsonable(ctx.results[name], drop_unknown=True)
        write_json(results_path, summary)

    progress(f"{label} benchmark for {material.id} complete; results in {results_path}")
    return ctx.results


__all__ = [
    "run_benchmark",
]
