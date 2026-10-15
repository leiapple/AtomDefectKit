"""Example: bulk and defect properties of random equiatomic BCC MoNbTaVW."""

import argparse

import numpy as np
from ase.build import bulk
from ase.io import write

from atomdefectkit import AlloyProperties
from atomdefectkit.utils.progress import progress


ALLOY_NAME = "MoNbTaVW"
COMPOSITION = {"Mo": 1, "Nb": 1, "Ta": 1, "V": 1, "W": 1}
INITIAL_LATTICE_CONSTANTS = {
    "Mo": 3.163,
    "Nb": 3.307,
    "Ta": 3.319,
    "V": 2.997,
    "W": 3.185,
}


def first_index_per_species(atoms):
    """Return one representative site index for each chemical species."""
    indices = {}
    for atom in atoms:
        indices.setdefault(atom.symbol, atom.index)
    return [indices[symbol] for symbol in COMPOSITION]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Calculate bulk and defect properties of random BCC "
            "MoNbTaVW with GRACE."
        )
    )
    parser.add_argument(
        "--model-name",
        default="GRACE-1L-OMAT-medium-ft-AM",
        help="GRACE foundation-model name.",
    )
    parser.add_argument(
        "--working-dir",
        default="Test_MoNbTaVW_grace",
        help="Output directory.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        nargs=3,
        default=(5, 5, 5),
        metavar=("NX", "NY", "NZ"),
        help="BCC conventional-cell repetitions.",
    )
    parser.add_argument("--initial-a0", type=float, default=3.194)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-elastic",
        action="store_true",
        help="Skip elastic constants when the Peierls calculation is also skipped.",
    )
    parser.add_argument(
        "--skip-vacancies",
        action="store_true",
        help="Skip representative vacancy calculations.",
    )
    parser.add_argument(
        "--skip-stacking-fault",
        action="store_true",
        help="Skip the alloy stacking-fault calculations.",
    )
    parser.add_argument(
        "--skip-peierls",
        action="store_true",
        help="Skip the alloy screw-dislocation Peierls-barrier calculation.",
    )
    parser.add_argument(
        "--neb-replicas",
        type=int,
        default=11,
        help="Number of images in the Peierls-barrier NEB path.",
    )
    args = parser.parse_args()

    progress(f"Loading the GRACE calculator: {args.model_name}")
    workflow = AlloyProperties(
        composition=COMPOSITION,
        model_name="grace",
        model_parameters={"model_name": args.model_name},
        device="cuda",
        working_dir=args.working_dir,
    )

    # Pure BCC reference energies are calculated with the same model and EOS
    # settings used for the alloy. These define one possible elemental reservoir
    # convention for mixing and vacancy energies.
    progress("Calculating pure-element BCC reference energies")
    reference_energies = {}
    reference_lattice_constants = {}
    eos_scales = np.linspace(0.97, 1.03, 13)
    for symbol, initial_a0 in INITIAL_LATTICE_CONSTANTS.items():
        progress(f"Fitting the {symbol} BCC reference EOS")
        reference = bulk(symbol, "bcc", a=initial_a0, cubic=True)
        _, _, a0_reference = workflow.calculate_equilibrium_a0_birch_murnaghan(
            reference,
            vol_range=eos_scales,
        )
        reference.set_cell([a0_reference] * 3, scale_atoms=True)
        reference_energies[symbol] = workflow.calculate_energy_per_atom(reference)
        reference_lattice_constants[symbol] = float(a0_reference)

    progress(f"Building the random equiatomic {ALLOY_NAME} BCC configuration")
    repetitions = tuple(args.repetitions)
    atoms = workflow.build_random_supercell(
        lattice_constant=args.initial_a0,
        repetitions=repetitions,
        seed=args.seed,
    )

    progress("Fitting the alloy equation of state")
    volumes, energies, alloy_a0 = (
        workflow.calculate_equilibrium_lattice_constant_birch_murnaghan(
            atoms,
            vol_range=eos_scales,
        )
    )
    atoms.set_cell(
        np.diag(np.asarray(repetitions, dtype=float) * alloy_a0),
        scale_atoms=True,
    )

    progress("Calculating simple alloy properties")
    properties = workflow.calculate_simple_properties(
        atoms,
        reference_energies=reference_energies,
    )
    properties.update(
        {
            "seed": args.seed,
            "repetitions": list(repetitions),
            "equilibrium_lattice_constant_A": alloy_a0,
            "reference_energies_eV_per_atom": reference_energies,
            "reference_lattice_constants_A": reference_lattice_constants,
            "eos_volumes_A3": volumes.tolist(),
            "eos_energies_eV": energies.tolist(),
        }
    )

    if not args.skip_stacking_fault:
        progress("Creating the random-alloy stacking-fault workflow")
        stacking_fault = workflow.create_stacking_fault_workflow(
            lattice_constant=alloy_a0,
            seed=args.seed,
            formula=ALLOY_NAME,
            info=f"GRACE seed {args.seed}",
            optimizer="FIRE",
            working_dir=workflow.path("stacking_fault"),
        )
        progress("Calculating the random-alloy (110) stacking-fault curve")
        sf_110 = stacking_fault.stacking_fault(
            a=(1, 1, -1),
            b=(1, 1, 2),
            miller=(1, -1, 0),
            distance=alloy_a0 / 2,
            layers=30,
            num_steps=20,
            fmax=0.005,
            steps=1000,
            write_xyz=True,
        )
        progress("Calculating the random-alloy (112) stacking-fault curve")
        sf_112 = stacking_fault.stacking_fault(
            a=(1, 1, -1),
            b=(-1, 1, 0),
            miller=(1, 1, 2),
            distance=alloy_a0 / 2,
            layers=40,
            num_steps=40,
            fmax=0.005,
            steps=1000,
            write_xyz=True,
        )
        properties["stacking_fault"] = {
            "seed": args.seed,
            "110_energy_eV_per_A2": sf_110,
            "112_energy_eV_per_A2": sf_112,
        }

    cij = None
    if not args.skip_elastic or not args.skip_peierls:
        progress("Calculating effective cubic elastic constants")
        cij = workflow.calculate_elastic_constants(atoms.copy(), verbose=False)
        properties["effective_cubic_elastic_constants_GPa"] = np.asarray(cij).tolist()

    if not args.skip_peierls:
        progress("Creating chemically matched alloy screw-dislocation endpoints")
        try:
            peierls = workflow.create_peierls_barrier_workflow(
                lattice_constant=alloy_a0,
                elastic_constant=cij,
                seed=args.seed,
                n_replicas=args.neb_replicas,
                optimizer="FIRE",
                model_label=f"GRACE seed {args.seed}",
                working_dir=workflow.path("peierls_barrier"),
            )
            write(peierls.path("initial.extxyz"), peierls.initial_config)
            write(peierls.path("final.extxyz"), peierls.final_config)
            progress("Relaxing the alloy Peierls-barrier endpoints")
            endpoint_difference = peierls.relax_initial_final(
                fmax=0.005,
                steps=10000,
            )
            progress("Running the alloy screw-dislocation NEB")
            peierls.run_neb(
                fmax=0.005,
                steps=10000,
                spring_constant=0.1,
            )
            peierls.plot_barrier(
                element=ALLOY_NAME,
                compare_vasp=False,
            )
            properties["peierls_barrier"] = {
                "seed": args.seed,
                "n_replicas": args.neb_replicas,
                "endpoint_energy_difference_eV": float(endpoint_difference),
                "energy_csv": peierls.path("peierls_barrier_data.csv"),
            }
        except ValueError as exc:
            progress(f"Skipping alloy Peierls-barrier calculation: {exc}")
            properties["peierls_barrier"] = {"skipped": str(exc)}

    if not args.skip_vacancies:
        progress("Calculating one representative vacancy per species")
        properties["representative_vacancies"] = (
            workflow.calculate_site_vacancy_formation_energies(
                atoms,
                indices=first_index_per_species(atoms),
                chemical_potentials=reference_energies,
                relax=True,
            )
        )

    structure_path = workflow.path(f"{ALLOY_NAME}_random_bcc.extxyz")
    write(structure_path, atoms)
    summary_path = workflow.save_simple_properties(
        properties,
        save_name=f"{ALLOY_NAME}_simple_properties.json",
    )
    progress(f"Saved structure: {structure_path}")
    progress(f"Saved properties: {summary_path}")


if __name__ == "__main__":
    main()
