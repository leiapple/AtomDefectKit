"""Run the B2 foundation-model workflow of La Rosa et al. (2025) for one or more compounds.

Steps, in order (choose with ``--steps``):

* ``elastic``: Birch-Murnaghan a0, cubic C11, C12, C44 and the Zener ratio
  (paper Table 1);
* ``apb``: (110) 1/2<111> APB energy from the tilt cell;
* ``gamma_surface``: (110) gamma surface, tilt cell with 40 layers, relaxation
  along the normal only (paper Appendix A.1, Fig. A.9);
* ``gamma_paths``: [001], [1-10] and [1-11] gamma paths (paper Fig. 2);
* ``peierls`` (experimental, not run by default): Peierls barriers from NEB in
  a periodic quadrupole, reported as E_P per unit length for
  tau_P = 2 pi E_P / b^2;
* ``core_energy``: core energies from relaxed monopoles,
  E_core = E_atm(R) - E(beta) ln(R / r_core) (paper Appendix A.2, Table 2).
  Needs per-atom energies: EAM (``--eam``) gives them; a model must too.

Each compound writes ``<output>/<formula>/summary.json`` plus the CSV files
and figures of each step.

Examples::

    uv run --extra grace python scripts/run_b2_foundation.py --material NiAl,CoTi,FeAl \\
        --model grace --model-param model_name=GRACE-2L-OMAT --device cuda
    uv run --extra nep python scripts/run_b2_foundation.py --material NiAl,CoTi,FeAl \\
        --model nep --device cpu
    uv run python scripts/run_b2_foundation.py --material NiAl \\
        --eam tests/data/NiAl_Mishin2009.eam.alloy
    # experimental, opt-in:
    uv run python scripts/run_b2_foundation.py --material NiAl \\
        --eam tests/data/NiAl_Mishin2009.eam.alloy --steps elastic,peierls \\
        --dislocations edge_001_110
    uv run python scripts/run_b2_foundation.py --material NiAl \\
        --eam tests/data/NiAl_Mishin2009.eam.alloy --steps core_energy
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from atomdefectkit.b2 import B2Crystal, B2Workflow, cubic_elastic_summary
from atomdefectkit.materials import resolve_material
from atomdefectkit.quadrupole import B2_QUADRUPOLE_GEOMETRIES
from atomdefectkit.results import to_jsonable

STEPS = ("elastic", "apb", "gamma_surface", "gamma_paths", "peierls", "core_energy")
#: Steps run by default. The Peierls NEB is experimental (start sites and
#: convergence still being fixed); request it with ``--steps ...,peierls``.
DEFAULT_STEPS = tuple(step for step in STEPS if step != "peierls")


def _parse_value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--material", required=True, help="Comma-separated B2 compounds, e.g. NiAl,CoTi,FeAl.")
    parser.add_argument("--initial-a0", type=float, default=None, help="Initial a0 for unregistered compounds.")
    parser.add_argument("--model", default="grace", help="Model backend, e.g. grace, mace, mattersim.")
    parser.add_argument(
        "--model-param", action="append", default=[], metavar="KEY=VALUE",
        help="Model parameter, repeatable, e.g. model_name=GRACE-2L-OMAT.",
    )
    parser.add_argument("--eam", default=None, help="EAM/alloy file to use instead of a foundation model.")
    parser.add_argument("--eam-stride", type=int, default=10, help="Keep every n-th EAM table point (speed).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", default="B2_foundation")
    parser.add_argument(
        "--steps", default=",".join(DEFAULT_STEPS),
        help=f"Comma-separated subset of {', '.join(STEPS)}. Default: all but peierls (experimental).",
    )
    parser.add_argument("--grid", type=int, default=16, help="Gamma-surface divisions per period.")
    parser.add_argument("--n-layers", type=int, default=40, help="Planes in the tilt cell.")
    parser.add_argument("--path-points", type=int, default=20, help="Increments per gamma path.")
    parser.add_argument(
        "--dislocations", default=",".join(B2_QUADRUPOLE_GEOMETRIES),
        help="Comma-separated dislocations for the Peierls and core-energy steps.",
    )
    parser.add_argument("--n-glide", type=int, default=8, help="Half the quadrupole cell length, in Peierls periods.")
    parser.add_argument("--height-ratio", type=float, default=None, help="Quadrupole cell height over length (1.0).")
    parser.add_argument(
        "--peierls-layout", choices=("quadrupolar", "same_plane"), default="quadrupolar",
        help="Cores on different glide planes (quadrupolar) or on one plane (earlier layout).",
    )
    parser.add_argument("--line-repeats", type=int, default=1, help="Lattice periods along the line.")
    parser.add_argument("--n-images", type=int, default=9, help="NEB images, endpoints included.")
    parser.add_argument("--fmax", type=float, default=1e-3, help="Force tolerance in eV/A.")
    parser.add_argument(
        "--core-cell", default="quick", choices=("quick", "paper"),
        help="Monopole cell for core energies: quick (40 A mobile radius) or paper (28 nm, ~0.5 M atoms).",
    )
    parser.add_argument(
        "--core-line-periods", type=int, default=None, metavar="N",
        help="Monopole length in lattice periods along the line (default: the paper's, 15-22 A; 1 is the smallest).",
    )
    parser.add_argument("--core-fmax", type=float, default=1e-2, help="Force tolerance for the monopoles, eV/A.")
    parser.add_argument(
        "--core-split", action="append", default=[], metavar="NAME=SEP",
        help="Start a dislocation's monopole as two partials SEP A apart, e.g. edge_-111_110=16.",
    )
    parser.add_argument(
        "--peierls-split", action="append", default=[], metavar="NAME=SEP",
        help="Start a dislocation's Peierls quadrupole as two b/2 partials SEP A apart, e.g. screw_-111_110=7.",
    )
    args = parser.parse_args(argv)
    args.steps = [step.strip() for step in args.steps.split(",") if step.strip()]
    unknown = set(args.steps) - set(STEPS)
    if unknown:
        parser.error(f"unknown steps: {sorted(unknown)}")
    args.dislocations = [name.strip() for name in args.dislocations.split(",") if name.strip()]
    unknown = set(args.dislocations) - set(B2_QUADRUPOLE_GEOMETRIES)
    if unknown:
        parser.error(f"unknown dislocations: {sorted(unknown)}")
    for option in ("core_split", "peierls_split"):
        splits = {}
        for item in getattr(args, option):
            key, _, value = item.partition("=")
            if key not in B2_QUADRUPOLE_GEOMETRIES:
                parser.error(f"unknown dislocation in --{option.replace('_', '-')}: {key}")
            splits[key] = float(value)
        setattr(args, option, splits)
    args.model_parameters = {}
    for item in args.model_param:
        key, _, value = item.partition("=")
        args.model_parameters[key] = _parse_value(value)
    return args


def run_material(name: str, args) -> dict:
    material = resolve_material(name, args.initial_a0, structure="b2")
    working_dir = Path(args.output_dir) / material.formula
    crystal = B2Crystal(material.species, material.initial_a0)
    if args.eam:
        from atomdefectkit.utils.eam import load_eam

        calculator = load_eam(args.eam, kind="eam/alloy", stride=args.eam_stride)
        workflow = B2Workflow(crystal, calculator=calculator, working_dir=working_dir)
        model = f"EAM {Path(args.eam).name}"
    else:
        workflow = B2Workflow(
            crystal, model_name=args.model, model_parameters=args.model_parameters,
            device=args.device, working_dir=working_dir,
        )
        model = f"{args.model} {args.model_parameters}"

    summary = {"formula": material.formula, "model": model, "method": "La Rosa et al., Acta Mater. 301 (2025)"}
    timings = {}

    start = time.time()
    _, _, a0 = workflow.calculate_equilibrium_lattice_constant()
    cij = np.asarray(workflow.calculate_elastic_constants(a0))
    summary["lattice_constant_A"] = a0
    summary["elastic"] = cubic_elastic_summary(cij)
    summary["elastic"]["Cij_GPa"] = cij.tolist()
    timings["elastic"] = time.time() - start

    if "apb" in args.steps:
        start = time.time()
        apb = workflow.calculate_apb_energy(lattice_constant=a0, n_layers=args.n_layers, fmax=args.fmax)
        summary["apb_energy_mJ_per_m2"] = 1000.0 * apb
        timings["apb"] = time.time() - start

    if "gamma_surface" in args.steps:
        start = time.time()
        surface = workflow.calculate_gamma_surface(
            lattice_constant=a0, n_u=args.grid, n_v=args.grid, n_layers=args.n_layers, fmax=args.fmax
        )
        summary["gamma_surface"] = {
            "csv": "gamma_surface/b2_gamma_surface.csv",
            "max_mJ_per_m2": 1000.0 * surface.max_energy,
            "apb_grid_mJ_per_m2": 1000.0 * surface.energy_at(0.5, 0.5),
        }
        timings["gamma_surface"] = time.time() - start

    if "gamma_paths" in args.steps:
        start = time.time()
        paths = workflow.calculate_gamma_paths(
            lattice_constant=a0, n_points=args.path_points, n_layers=args.n_layers, fmax=args.fmax
        )
        summary["gamma_paths_max_mJ_per_m2"] = {key: 1000.0 * max(values) for key, values in paths.items()}
        timings["gamma_paths"] = time.time() - start

    if "peierls" in args.steps:
        summary["peierls"] = {}
        for dislocation in args.dislocations:
            start = time.time()
            summary["peierls"][dislocation] = workflow.calculate_peierls_barrier(
                dislocation, cij, lattice_constant=a0, n_glide=args.n_glide,
                layout=args.peierls_layout, height_ratio=args.height_ratio,
                partial_separation=args.peierls_split.get(dislocation, 0.0),
                line_repeats=args.line_repeats, n_images=args.n_images, fmax=args.fmax,
            )
            timings[f"peierls_{dislocation}"] = time.time() - start

    if "core_energy" in args.steps:
        summary["core_energy"] = {}
        for dislocation in args.dislocations:
            start = time.time()
            try:
                summary["core_energy"][dislocation] = workflow.calculate_core_energy(
                    dislocation, cij, lattice_constant=a0, paper_cell=args.core_cell == "paper",
                    partial_separation=args.core_split.get(dislocation), fmax=args.core_fmax,
                    line_periods=args.core_line_periods,
                )
            except NotImplementedError as error:  # the calculator gives no per-atom energies
                summary["core_energy"][dislocation] = {"error": str(error)}
            timings[f"core_energy_{dislocation}"] = time.time() - start

    summary["timings_s"] = timings
    working_dir.mkdir(parents=True, exist_ok=True)
    with (working_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(to_jsonable(summary), stream, indent=2)
    return summary


def main(argv=None):
    args = parse_args(argv)
    for name in args.material.split(","):
        summary = run_material(name.strip(), args)
        brief = {k: v for k, v in summary.items() if k not in ("peierls", "core_energy")}
        brief["core_energy_eV_per_A"] = {
            key: result.get("core_energy_eV_per_A", result.get("error"))
            for key, result in summary.get("core_energy", {}).items()
        }
        print(json.dumps(to_jsonable(brief), indent=2))


if __name__ == "__main__":
    main()
