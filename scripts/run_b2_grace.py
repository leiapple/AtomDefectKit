"""Run the ordered-B2 GRACE workflow: EOS, elastic constants, gamma lines and an optional Peierls barrier.

Gamma lines are in J/m^2 (``gamma_lines/b2_gamma_lines.csv``). The bulk and
gamma-line part is also covered by the generic benchmark,
``atomdefectkit --model grace --material NiAl --steps basic,stacking_fault``;
this script adds the Peierls barrier from supplied NEB endpoints.

Examples::

    uv run --extra grace python scripts/run_b2_grace.py --material NiAl
    uv run --extra grace python scripts/run_b2_grace.py --material CuZn --initial-a0 2.95
    uv run --extra grace python scripts/run_b2_grace.py --material NiAl --skip-gamma \\
        --peierls-initial initial.xyz --peierls-final final.xyz --dislocation-count 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read

from atomdefectkit.b2 import B2Crystal, B2Workflow
from atomdefectkit.materials import B2, resolve_material


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", help="Deprecated: corner and body-centre species, e.g. Ni Al.")
    parser.add_argument(
        "--material",
        default=None,
        help="B2 compound, corner species first, e.g. NiAl. Registered: NiAl, CoTi, FeAl.",
    )
    parser.add_argument(
        "--initial-a0",
        "--a0",
        dest="initial_a0",
        type=float,
        default=None,
        help="Initial lattice constant in Angstrom; required for unregistered compounds.",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", "--working-dir", dest="output_dir", default=None)
    parser.add_argument("--skip-gamma", action="store_true")
    parser.add_argument("--model-name", default="GRACE-1L-OMAT", help="Exact GRACE foundation-model name")
    parser.add_argument("--peierls-initial", help="Relaxed initial dislocation endpoint")
    parser.add_argument("--peierls-final", help="Relaxed final dislocation endpoint")
    parser.add_argument("--n-images", "--neb-replicas", dest="n_images", type=int, default=11)
    parser.add_argument(
        "--dislocation-count",
        type=int,
        help="Number of equivalent dislocations represented by the NEB cell",
    )
    args = parser.parse_args(argv)
    if args.species:
        if len(args.species) != 2 or args.material:
            parser.error("give --material NiAl (or, deprecated, exactly two species)")
        args.material = "".join(args.species)
    if not args.material:
        parser.error("--material is required")
    return args


def main(argv=None):
    args = parse_args(argv)
    material = resolve_material(args.material, args.initial_a0, structure="b2")
    formula = material.formula
    working_dir = Path(args.output_dir or f"B2_{formula}_grace")
    workflow = B2Workflow(
        B2Crystal(material.species, material.initial_a0),
        model_name="grace",
        model_parameters={"model_name": args.model_name},
        device=args.device,
        working_dir=working_dir,
    )

    volumes, energies, a0 = workflow.calculate_equilibrium_lattice_constant()
    cij = workflow.calculate_elastic_constants(a0)
    working_dir.mkdir(parents=True, exist_ok=True)
    with (working_dir / "bulk_results.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "formula": formula,
                "model_name": args.model_name,
                "lattice_constant_A": a0,
                "volumes_A3": volumes.tolist(),
                "energies_eV": energies.tolist(),
                "elastic_constants_GPa": np.asarray(cij).tolist(),
            },
            stream,
            indent=2,
        )

    if not args.skip_gamma:
        # The {011}<100> and {1-10}<111> paths defined by the B2 prototype.
        workflow.calculate_gamma_lines(list(B2.stacking_faults.values()), lattice_constant=a0)

    if bool(args.peierls_initial) != bool(args.peierls_final):
        raise ValueError("Provide both --peierls-initial and --peierls-final.")
    if args.peierls_initial:
        if args.dislocation_count is None:
            raise ValueError("Provide --dislocation-count with Peierls endpoints.")
        peierls = workflow.create_peierls_workflow(
            read(args.peierls_initial),
            read(args.peierls_final),
            label="GRACE",
            n_images=args.n_images,
            dislocation_count=args.dislocation_count,
        )
        peierls.run_neb()
        peierls.plot_barrier(compound=formula)


if __name__ == "__main__":
    main()
