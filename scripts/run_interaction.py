"""Solute--screw-dislocation interaction energies for one BCC host and one model.

Examples::

    # Substitutional map within 10 A of the core, W host, GRACE foundation model
    uv run --extra grace python scripts/run_interaction.py --model grace --host W \\
        --mode substitutional --solutes Re,Ta,Mo --r-cut 10

    # C at the named core sites, thickness scan h = 1..10 b, a locally trained GRACE model
    uv run --extra grace python scripts/run_interaction.py --grace-model-path MODEL/final_model \\
        --host W --mode scan --solutes C --site P --line-repeats 1-10

    # C/N/O relaxed from every O/T site within 6 A of the core
    uv run --extra grace python scripts/run_interaction.py --model grace --host W \\
        --mode interstitial --solutes C,N,O --r-cut 6 --reference same_cell
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from atomdefectkit import load_model  # noqa: E402
from atomdefectkit.benchmarks import BCC_INITIAL_A0  # noqa: E402
from atomdefectkit.interaction import (  # noqa: E402
    CORE_SITES,
    INTERSTITIAL_REFERENCES,
    SoluteDislocationInteraction,
    load_line_concentration_reference,
    plot_interaction_map,
    plot_line_length_scan,
)


def parse_range(text: str) -> list[int]:
    """Parse ``"1-10"`` or ``"1,2,4"`` into a list of integers."""
    if "-" in text:
        first, last = (int(value) for value in text.split("-"))
        return list(range(first, last + 1))
    return [int(value) for value in text.split(",")]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="Registered model backend, e.g. grace, mace, pace.")
    model.add_argument("--grace-model-path", type=Path, help="Folder of a locally trained GRACE model.")
    parser.add_argument("--model-params", default="{}", help="JSON parameters for --model.")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:<index> or cpu.")
    parser.add_argument("--host", default="W", help="BCC host element.")
    parser.add_argument("--initial-a0", type=float, default=None, help="Starting lattice constant (A).")
    parser.add_argument("--mode", choices=("substitutional", "interstitial", "site", "scan"), required=True)
    parser.add_argument("--solutes", required=True, help="Comma-separated solute species.")
    parser.add_argument("--r-cut", type=float, default=None, help="Site cutoff radius in A (map modes).")
    parser.add_argument("--sizemults", default="5,4.5", help="In-plane dipole size, e.g. 5,4.5.")
    parser.add_argument("--line-repeat", type=int, default=1, help="Cell thickness along the line, in b.")
    parser.add_argument("--line-repeats", default="1-10", help="Thicknesses for --mode scan.")
    parser.add_argument("--site", default="P", help=f"Named core site for site/scan modes: {sorted(CORE_SITES)}.")
    parser.add_argument("--n-per-core", type=int, choices=(1, 2), default=None,
                        help="Solutes per core (default: 1 for maps, 2 for named sites).")
    parser.add_argument("--reference", choices=INTERSTITIAL_REFERENCES, default="bulk_octahedral")
    parser.add_argument("--no-symmetry", action="store_true", help="Calculate all substitutional sites.")
    parser.add_argument("--fmax", type=float, default=0.01)
    parser.add_argument("--optimizer", default="BFGS")
    parser.add_argument("--working-dir", default=None, help="Default: interaction_<host>.")
    return parser.parse_args(argv)


def build_calculator(args):
    if args.grace_model_path is not None:
        from tensorpotential.calculator import TPCalculator

        return TPCalculator(str(args.grace_model_path))
    return load_model(args.model, json.loads(args.model_params), device=args.device)


def main(argv=None):
    args = parse_args(argv)
    sizemults = tuple(float(value) for value in args.sizemults.split(","))
    working_dir = Path(args.working_dir or f"interaction_{args.host}")
    workflow = SoluteDislocationInteraction(
        args.host,
        calculator=build_calculator(args),
        initial_lattice_constant=args.initial_a0 or BCC_INITIAL_A0.get(args.host),
        sizemults=sizemults,
        line_repeat=args.line_repeat,
        fmax=args.fmax,
        optimizer=args.optimizer,
        working_dir=working_dir,
    )
    out = Path(workflow.working_dir)

    for solute in args.solutes.split(","):
        if args.mode == "substitutional":
            frame = workflow.substitutional_map(solute, r_cut=args.r_cut or 10.0, symmetry=not args.no_symmetry,
                                                n_per_core=args.n_per_core or 1)
            plot_interaction_map(frame, out / f"{args.host}_{solute}_substitutional_map.png",
                                 title=f"{solute} in {args.host}")
        elif args.mode == "interstitial":
            workflow.interstitial_map(solute, r_cut=args.r_cut or 6.0, reference=args.reference)
        elif args.mode == "site":
            result = workflow.interstitial(solute, site=args.site, n_per_core=args.n_per_core or 2,
                                           reference=args.reference)
            print(f"{args.host}-{solute} {args.site}: E_int = {result['E_int_eV_per_solute']:+.4f} eV/solute")
        else:
            frame = workflow.scan_line_length(solute, parse_range(args.line_repeats), site=args.site,
                                              n_per_core=args.n_per_core or 2, reference=args.reference)
            try:
                reference = load_line_concentration_reference(args.host, solute)
            except KeyError:
                reference = None
            plot_line_length_scan(frame, out / f"{args.host}_{solute}_line_length_scan.png",
                                  reference=reference)

    print(f"Results: {workflow.save_results()}")


if __name__ == "__main__":
    main()
