"""Simple bulk and point-defect workflows for substitutional BCC alloys."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import json

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.data import atomic_numbers

from atomdefectkit.basic_properties import BasicProperties


class AlloyProperties(BasicProperties):
    """Calculate simple properties of random substitutional BCC alloys.

    The workflow keeps alloy construction separate from calculator loading. A
    composition defines target fractions, while each generated structure stores
    its realized integer composition and random seed in ``Atoms.info``.
    """

    def __init__(
        self,
        composition: Mapping[str, float],
        crystal_structure: str = "bcc",
        chemical_potentials: Mapping[str, float] | None = None,
        **kwargs,
    ):
        """Initialize an alloy workflow.

        Args:
            composition: Element fractions or positive relative amounts, for
                example ``{"Nb": 1, "Mo": 1, "Ta": 1, "W": 1}``.
            crystal_structure: Parent lattice. The first implementation supports
                substitutional BCC alloys only.
            chemical_potentials: Optional elemental chemical potentials in eV/atom
                used for species-aware defect formation energies.
            **kwargs: Arguments forwarded to :class:`BasicProperties`, including
                ``calculator``, ``model_name``, ``model_parameters``, ``device``,
                and ``working_dir``.
        """
        crystal_structure = crystal_structure.lower()
        if crystal_structure != "bcc":
            raise ValueError(
                "AlloyProperties currently supports only substitutional BCC alloys."
            )

        self.composition = self._normalize_composition(composition)
        self.crystal_structure = crystal_structure
        self.chemical_potentials = self._validate_element_values(
            chemical_potentials or {}, "chemical_potentials"
        )
        super().__init__(**kwargs)

    @staticmethod
    def _normalize_composition(composition: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(composition, Mapping) or not composition:
            raise ValueError("composition must be a non-empty mapping of element to amount.")

        amounts = {}
        for symbol, amount in composition.items():
            if symbol not in atomic_numbers:
                raise ValueError(f"Unknown chemical element: {symbol!r}.")
            try:
                value = float(amount)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Composition amount for {symbol} must be numeric.") from exc
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Composition amount for {symbol} must be positive and finite.")
            amounts[symbol] = value

        total = sum(amounts.values())
        return {symbol: value / total for symbol, value in amounts.items()}

    @staticmethod
    def _validate_element_values(
        values: Mapping[str, float], name: str
    ) -> dict[str, float]:
        validated = {}
        for symbol, value in values.items():
            if symbol not in atomic_numbers:
                raise ValueError(f"Unknown chemical element in {name}: {symbol!r}.")
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}[{symbol!r}] must be numeric.") from exc
            if not np.isfinite(numeric_value):
                raise ValueError(f"{name}[{symbol!r}] must be finite.")
            validated[symbol] = numeric_value
        return validated

    def _allocate_species_counts(self, atom_count: int) -> dict[str, int]:
        """Convert target fractions to exact integer counts using largest remainders."""
        if atom_count < len(self.composition):
            raise ValueError(
                f"The structure has {atom_count} sites for {len(self.composition)} species. "
                "Use a larger supercell so every species can be represented."
            )

        symbols = list(self.composition)
        raw_counts = np.array([self.composition[symbol] * atom_count for symbol in symbols])
        counts = np.floor(raw_counts).astype(int)
        remaining = atom_count - int(counts.sum())
        remainder_order = np.argsort(-(raw_counts - counts), kind="stable")
        counts[remainder_order[:remaining]] += 1

        allocated = dict(zip(symbols, counts.tolist()))
        missing = [symbol for symbol, count in allocated.items() if count == 0]
        if missing:
            raise ValueError(
                "The requested supercell is too small to represent: "
                + ", ".join(missing)
                + "."
            )
        return allocated

    def build_random_supercell(
        self,
        lattice_constant: float,
        repetitions: Sequence[int] = (4, 4, 4),
        seed: int | None = 42,
    ) -> Atoms:
        """Build a random substitutional BCC supercell with exact species counts."""
        repetitions = tuple(int(value) for value in repetitions)
        if len(repetitions) != 3 or any(value <= 0 for value in repetitions):
            raise ValueError("repetitions must contain three positive integers.")
        if not np.isfinite(lattice_constant) or lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be positive and finite.")

        host = next(iter(self.composition))
        atoms = bulk(
            host,
            self.crystal_structure,
            a=float(lattice_constant),
            cubic=True,
        ).repeat(repetitions)
        counts = self._allocate_species_counts(len(atoms))

        symbols = np.concatenate(
            [np.repeat(symbol, count) for symbol, count in counts.items()]
        )
        rng = np.random.default_rng(seed)
        rng.shuffle(symbols)
        atoms.set_chemical_symbols(symbols.tolist())
        atoms.info.update(
            {
                "config_type": "bcc_random_alloy",
                "alloy_composition": self.get_composition(atoms),
                "alloy_repetitions": repetitions,
                "alloy_seed": seed,
            }
        )
        return atoms

    @staticmethod
    def _get_repetitions(structure: Atoms) -> tuple[int, int, int]:
        repetitions = structure.info.get("alloy_repetitions")
        if repetitions is None or len(repetitions) != 3:
            raise ValueError(
                "The structure does not contain alloy_repetitions metadata. "
                "Build it with build_random_supercell()."
            )
        return tuple(int(value) for value in repetitions)

    @staticmethod
    def get_composition(structure: Atoms) -> dict[str, float]:
        """Return the realized atomic fractions of an ASE structure."""
        if not isinstance(structure, Atoms) or len(structure) == 0:
            raise ValueError("structure must be a non-empty ASE Atoms object.")
        counts = Counter(structure.get_chemical_symbols())
        return {
            symbol: count / len(structure)
            for symbol, count in sorted(counts.items())
        }

    def calculate_energy_per_atom(self, structure: Atoms) -> float:
        """Return potential energy per atom in eV/atom."""
        atoms = structure.copy()
        atoms.calc = self.calculator
        return float(atoms.get_potential_energy() / len(atoms))

    def create_stacking_fault_workflow(
        self,
        lattice_constant: float,
        seed: int | None = 42,
        formula: str | None = None,
        info: str = "Calculated",
        optimizer: str = "FIRE",
        working_dir: str | None = None,
    ):
        """Create a stacking-fault workflow with a random alloy slab.

        The slab is cut from a conventional BCC parent cell and decorated only
        after orientation. This avoids interpreting crystallographic fault
        vectors relative to an already repeated alloy supercell.
        """
        from atomdefectkit.stacking_fault import AlloyStackingFaultWorkflow

        if not np.isfinite(lattice_constant) or lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be positive and finite.")

        host = next(iter(self.composition))
        parent = bulk(
            host,
            self.crystal_structure,
            a=float(lattice_constant),
            cubic=True,
        )
        formula = formula or "".join(self.composition)
        return AlloyStackingFaultWorkflow(
            atoms=parent,
            calculator=self.calculator,
            composition=self.composition,
            seed=seed,
            formula=formula,
            info=info,
            optimizer=optimizer,
            working_dir=working_dir or self.working_dir,
        )

    def create_peierls_barrier_workflow(
        self,
        lattice_constant: float,
        elastic_constant,
        seed: int | None = 42,
        n_replicas: int = 11,
        optimizer: str = "FIRE",
        model_label: str = "Calculated",
        working_dir: str | None = None,
    ):
        """Create chemically matched alloy screw-dislocation NEB endpoints.

        The initial and translated dipole structures receive the same species at
        every atom index. NEB interpolation therefore moves atoms without
        changing or exchanging their chemical identities.
        """
        from atomdefectkit.neb import BCCScrewDislocPeierlsBarrier
        from atomdefectkit.screw import BCCScrewDislocation

        if not np.isfinite(lattice_constant) or lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be positive and finite.")
        if int(n_replicas) < 3:
            raise ValueError("n_replicas must be at least 3.")

        output_dir = working_dir or self.working_dir
        host = next(iter(self.composition))
        screw = BCCScrewDislocation(
            element=host,
            lattice_constant=float(lattice_constant),
            elastic_constant=elastic_constant,
            calculator=self.calculator,
            working_dir=output_dir,
        )

        initial_dislocation = screw.create_dislocation_object()
        final_dislocation = screw.create_dislocation_object()
        _, initial, _ = screw.build_dislocation_dipole_ase(
            initial_dislocation,
            disloc_center=(0.0, 0.0, 0.0),
        )
        _, final, _ = screw.build_dislocation_dipole_ase(
            final_dislocation,
            disloc_center=(float(lattice_constant) * np.sqrt(6.0) / 3.0, 0.0, 0.0),
        )
        if len(initial) != len(final):
            raise ValueError(
                "Initial and final dislocation dipoles have different atom counts."
            )

        counts = self._allocate_species_counts(len(initial))
        symbols = np.concatenate(
            [np.repeat(symbol, count) for symbol, count in counts.items()]
        )
        rng = np.random.default_rng(seed)
        rng.shuffle(symbols)
        composition = {
            symbol: count / len(initial) for symbol, count in sorted(counts.items())
        }
        for endpoint, label in ((initial, "initial"), (final, "final")):
            endpoint.set_chemical_symbols(symbols.tolist())
            endpoint.info.update(
                {
                    "config_type": "bcc_random_alloy_screw_dislocation",
                    "alloy_composition": composition,
                    "alloy_seed": seed,
                    "peierls_endpoint": label,
                }
            )

        return BCCScrewDislocPeierlsBarrier(
            initial_config=initial,
            final_config=final,
            calc=self.calculator,
            model_name=model_label,
            Nreplica=int(n_replicas),
            optimizer=optimizer,
            working_dir=output_dir,
        )

    def calculate_equilibrium_lattice_constant_relax(
        self, structure: Atoms, fmax: float = 0.01
    ) -> float:
        """Relax a generated alloy supercell and return its parent BCC lattice constant."""
        repetitions = self._get_repetitions(structure)
        relaxed_supercell_length = super().calculate_equilibrium_a0_relax(
            structure, fmax=fmax
        )
        return float(relaxed_supercell_length / repetitions[0])

    def calculate_equilibrium_lattice_constant_birch_murnaghan(
        self,
        structure: Atoms,
        vol_range=np.linspace(0.99, 1.01, 30),
    ):
        """Fit an EOS and return the parent BCC lattice constant for a supercell."""
        repetitions = self._get_repetitions(structure)
        volumes, energies, equilibrium_supercell_length = (
            super().calculate_equilibrium_a0_birch_murnaghan(
                structure, vol_range=vol_range
            )
        )
        parent_lattice_constant = equilibrium_supercell_length / np.cbrt(
            np.prod(repetitions)
        )
        return volumes, energies, float(parent_lattice_constant)

    def calculate_mixing_enthalpy(
        self,
        structure: Atoms,
        reference_energies: Mapping[str, float],
    ) -> float:
        """Return zero-pressure mixing energy in eV/atom.

        ``reference_energies`` must contain a same-calculator reference energy
        per atom for every species in ``structure``. For relaxed zero-pressure
        structures this energy difference is conventionally reported as the
        mixing enthalpy.
        """
        references = self._validate_element_values(reference_energies, "reference_energies")
        composition = self.get_composition(structure)
        missing = sorted(set(composition) - set(references))
        if missing:
            raise ValueError(
                "Missing reference energies for: " + ", ".join(missing) + "."
            )
        reference = sum(composition[symbol] * references[symbol] for symbol in composition)
        return self.calculate_energy_per_atom(structure) - reference

    def calculate_simple_properties(
        self,
        structure: Atoms,
        reference_energies: Mapping[str, float] | None = None,
    ) -> dict:
        """Summarize composition, energy, and volume for one alloy configuration."""
        result = {
            "formula": structure.get_chemical_formula(mode="metal"),
            "num_atoms": len(structure),
            "composition": self.get_composition(structure),
            "energy_per_atom_eV": self.calculate_energy_per_atom(structure),
            "volume_per_atom_A3": float(structure.get_volume() / len(structure)),
        }
        if reference_energies is not None:
            result["mixing_enthalpy_eV_per_atom"] = self.calculate_mixing_enthalpy(
                structure, reference_energies
            )
        return result

    def save_simple_properties(
        self,
        properties: Mapping,
        save_name: str = "alloy_properties.json",
    ) -> str:
        """Save a simple alloy-property summary as JSON in the working directory."""
        output_path = self.path(save_name)
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(dict(properties), file, indent=2)
        return output_path

    def calculate_vacancy_formation_energy(
        self,
        structure: Atoms,
        index: int = 0,
        chemical_potentials: Mapping[str, float] | None = None,
        relax: bool = True,
    ) -> float:
        """Calculate a species- and site-resolved vacancy formation energy.

        The convention is ``E_defect - E_perfect + mu_removed``. The supplied
        structure should already represent the desired relaxed alloy state.
        """
        if not 0 <= index < len(structure):
            raise IndexError(f"Vacancy index {index} is outside a {len(structure)}-atom structure.")

        potentials = self._validate_element_values(
            chemical_potentials or self.chemical_potentials,
            "chemical_potentials",
        )
        removed_symbol = structure[index].symbol
        if removed_symbol not in potentials:
            raise ValueError(
                f"A chemical potential is required for removed species {removed_symbol}."
            )

        perfect = structure.copy()
        perfect.calc = self.calculator
        perfect_energy = perfect.get_potential_energy()

        vacancy = structure.copy()
        del vacancy[index]
        vacancy.calc = self.calculator
        if relax:
            vacancy = self.relax_fire_bfgs(
                vacancy,
                logfile=f"vacancy_{removed_symbol}_{index}",
            )
        vacancy_energy = vacancy.get_potential_energy()
        return float(vacancy_energy - perfect_energy + potentials[removed_symbol])

    def calculate_site_vacancy_formation_energies(
        self,
        structure: Atoms,
        indices: Sequence[int] | None = None,
        chemical_potentials: Mapping[str, float] | None = None,
        relax: bool = True,
    ) -> list[dict]:
        """Calculate vacancy energies for selected sites with site/species labels."""
        selected_indices = range(len(structure)) if indices is None else indices
        results = []
        for index in selected_indices:
            symbol = structure[index].symbol
            energy = self.calculate_vacancy_formation_energy(
                structure,
                index=index,
                chemical_potentials=chemical_potentials,
                relax=relax,
            )
            results.append({"index": int(index), "symbol": symbol, "energy_eV": energy})
        return results
