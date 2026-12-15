"""Relax the four (110) B2 dislocations of La Rosa et al. 2025 (Fig. 3/4) with an EAM potential.

Example (NiAl, EAM09, prototyping cell)::

    python scripts/run_b2_eam_test.py --material NiAl \
        --eam tests/data/NiAl_Mishin2009.eam.alloy --out NiAl_dislocations

Uses the package's EAM calculator (:func:`atomdefectkit.utils.eam.load_eam`),
which gives per-atom energies for E_atm(R). ``--paper-cell`` switches to the
paper's 28 nm cells (about 0.5 M atoms; slow). For the benchmark, the
``core_energy`` step of ``scripts/run_b2_foundation.py`` does the same with any
calculator that gives per-atom energies.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from atomdefectkit.bulk import elastic_constants, relax_lattice_constant
from atomdefectkit.dislocation import DislocationMonopole, b2_monopole_cell
from atomdefectkit.materials import (
    LA_ROSA_2025_CORE_ENERGIES_EV_PER_A,
    LA_ROSA_2025_CORE_RADII_A,
    get_material,
)
from atomdefectkit.utils.eam import load_eam

RADII = (5.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0)



def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--material", default="NiAl")
    parser.add_argument("--eam", type=Path, required=True, help="eam/alloy potential file")
    parser.add_argument("--output-dir", "--out", dest="output_dir", type=Path, default=Path("b2_dislocations"))
    parser.add_argument("--paper-cell", action="store_true", help="use the paper's 28 nm cells")
    parser.add_argument("--line-periods", type=int, default=None, help="cell length in lattice periods along the line")
    parser.add_argument("--fmax", type=float, default=0.005)
    parser.add_argument("--max-steps", "--steps", dest="max_steps", type=int, default=5000)
    parser.add_argument(
        "--split",
        nargs="*",
        default=[],
        metavar="NAME=SEP",
        help="also start a dislocation as two partials, e.g. edge_-111_110=16",
    )
    args = parser.parse_args()

    material = get_material(args.material)
    calc = load_eam(args.eam, kind="eam/alloy")
    a0 = relax_lattice_constant(material.build(), calc)
    cij = elastic_constants(material.build(a0), calc).cij
    print(f"a0 = {a0:.4f} A, C11/C12/C44 = {cij[0, 0]:.1f}/{cij[0, 1]:.1f}/{cij[3, 3]:.1f} GPa")

    runs = [(name, None) for name in material.prototype.dislocations]
    runs += [(item.split("=")[0], float(item.split("=")[1])) for item in args.split]
    rows = []
    for name, separation in runs:
        label = name if separation is None else f"{name}_split{separation:g}"
        workflow = DislocationMonopole(material, a0, cij, calc, name, working_dir=args.output_dir / label)
        cell = b2_monopole_cell(material.id, name, quick=not args.paper_cell)
        if args.line_periods is not None:
            cell = {"radius": cell["radius"], "boundary_width": cell["boundary_width"],
                    "line_repeats": args.line_periods}
        atoms = workflow.build(**cell, partial_separation=separation)
        relaxed = workflow.relax(fmax=args.fmax, max_steps=args.max_steps)
        relaxed.write(workflow.path("relaxed.extxyz"))
        workflow.plot_differential_displacement_map()
        row = {"run": label, "n_atoms": len(atoms), "energy_eV": relaxed.get_potential_energy()}
        row["pre_log_eV_per_A"] = workflow.pre_log_factor()
        profile = workflow.energy_profile(RADII)
        for radius, energy in zip(profile["radius"], profile["excess_energy_per_length"], strict=False):
            row[f"E_atm_R{radius:g}_eV_per_A"] = float(energy)
        # E_core(r_core) = E_atm(R) - E(beta) ln(R / r_core), averaged over R >= r_core (paper Eq. A.1).
        r_core = LA_ROSA_2025_CORE_RADII_A.get(material.id, {}).get(name)
        if r_core is not None:
            radii = np.asarray(profile["radius"])
            curve = profile["excess_energy_per_length"] - profile["pre_log_factor"] * np.log(radii / r_core)
            row["r_core_A"] = r_core
            row["E_core_eV_per_A"] = float(curve[radii >= r_core].mean())
            row["paper_E_core_eV_per_A"] = LA_ROSA_2025_CORE_ENERGIES_EV_PER_A[material.id][name]
        rows.append(row)
        print(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "summary.csv", "w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Core energy: E_core(r_core) = E_atm(R) - pre_log * ln(R / r_core), mean over R >= r_core.")
    for row in rows:
        if "E_core_eV_per_A" in row:
            print(f"{row['run']:28s} E_core = {row['E_core_eV_per_A']:.2f} eV/A "
                  f"(paper {row['paper_E_core_eV_per_A']:.2f}, r_core {row['r_core_A']:g} A)")
    print(f"Summary: {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
