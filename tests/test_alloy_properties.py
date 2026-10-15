import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes

from atomdefectkit import AlloyProperties, AlloyStackingFaultWorkflow
from atomdefectkit.neb import BCCScrewDislocPeierlsBarrier


class AdditiveSpeciesCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, energies):
        super().__init__()
        self.energies = energies

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = sum(
            self.energies[symbol] for symbol in atoms.get_chemical_symbols()
        )
        self.results["forces"] = np.zeros((len(atoms), 3))


class VolumeWellCalculator(Calculator):
    implemented_properties = ["energy"]

    def __init__(self, target_volume):
        super().__init__()
        self.target_volume = target_volume

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = (atoms.get_volume() - self.target_volume) ** 2


def make_workflow(**kwargs):
    calculator = AdditiveSpeciesCalculator(
        {"Nb": -10.0, "Mo": -11.0, "Ta": -12.0, "W": -13.0}
    )
    return AlloyProperties(
        composition={"Nb": 1, "Mo": 1, "Ta": 1, "W": 1},
        calculator=calculator,
        **kwargs,
    )


def test_random_bcc_alloy_has_exact_equiatomic_composition():
    workflow = make_workflow()
    atoms = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=42)

    assert len(atoms) == 16
    assert workflow.get_composition(atoms) == {
        "Mo": 0.25,
        "Nb": 0.25,
        "Ta": 0.25,
        "W": 0.25,
    }
    assert atoms.info["alloy_seed"] == 42
    assert atoms.info["config_type"] == "bcc_random_alloy"


def test_random_alloy_seed_is_reproducible():
    workflow = make_workflow()
    first = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=7)
    second = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=7)
    third = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=8)

    assert first.get_chemical_symbols() == second.get_chemical_symbols()
    assert first.get_chemical_symbols() != third.get_chemical_symbols()


def test_alloy_stacking_fault_slab_has_reproducible_exact_composition(tmp_path):
    workflow = make_workflow(working_dir=tmp_path)
    first = workflow.create_stacking_fault_workflow(
        lattice_constant=3.2,
        seed=7,
        working_dir=tmp_path / "first",
    )
    second = workflow.create_stacking_fault_workflow(
        lattice_constant=3.2,
        seed=7,
        working_dir=tmp_path / "second",
    )

    assert isinstance(first, AlloyStackingFaultWorkflow)

    first_slab = first.atoms.repeat((2, 2, 2))
    second_slab = second.atoms.repeat((2, 2, 2))
    first._prepare_slab(first_slab)
    second._prepare_slab(second_slab)

    assert first_slab.get_chemical_symbols() == second_slab.get_chemical_symbols()
    assert workflow.get_composition(first_slab) == {
        "Mo": 0.25,
        "Nb": 0.25,
        "Ta": 0.25,
        "W": 0.25,
    }
    assert first_slab.info["alloy_seed"] == 7
    assert first_slab.info["config_type"] == "bcc_random_alloy_stacking_fault_slab"


def test_alloy_stacking_fault_curve_runs_with_decorated_slab(tmp_path):
    workflow = make_workflow(working_dir=tmp_path)
    stacking_fault = workflow.create_stacking_fault_workflow(
        lattice_constant=3.2,
        seed=42,
        working_dir=tmp_path / "stacking_fault",
    )

    energies = stacking_fault.stacking_fault(
        a=(1, 1, -1),
        b=(1, 1, 2),
        miller=(1, -1, 0),
        distance=1.6,
        layers=2,
        num_steps=1,
        fmax=0.01,
        steps=2,
        write_xyz=False,
    )

    assert len(energies) == 2
    assert np.allclose(energies, 0.0)
    assert (tmp_path / "stacking_fault" / "NbMoTaW_1--1-0_stacking_fault.png").is_file()


def test_alloy_peierls_endpoints_preserve_atom_species(tmp_path):
    workflow = make_workflow(working_dir=tmp_path)
    cij = np.zeros((6, 6))
    cij[:3, :3] = 120.0
    np.fill_diagonal(cij[:3, :3], 200.0)
    np.fill_diagonal(cij[3:, 3:], 40.0)

    peierls = workflow.create_peierls_barrier_workflow(
        lattice_constant=3.2,
        elastic_constant=cij,
        seed=9,
        n_replicas=5,
        working_dir=tmp_path / "peierls",
    )

    assert isinstance(peierls, BCCScrewDislocPeierlsBarrier)
    assert peierls.Nreplica == 5
    assert peierls.initial_config.get_chemical_symbols() == (
        peierls.final_config.get_chemical_symbols()
    )
    realized = workflow.get_composition(peierls.initial_config)
    counts = np.array(
        [
            peierls.initial_config.get_chemical_symbols().count(symbol)
            for symbol in workflow.composition
        ]
    )
    assert max(counts) - min(counts) == 1
    assert sum(realized.values()) == pytest.approx(1.0)
    assert peierls.initial_config.info["alloy_composition"] == realized
    assert peierls.initial_config.info["alloy_seed"] == 9
    assert peierls.initial_config.info["peierls_endpoint"] == "initial"
    assert peierls.final_config.info["peierls_endpoint"] == "final"


def test_neb_rejects_endpoint_species_mismatch(tmp_path):
    initial = make_workflow().build_random_supercell(
        3.2,
        repetitions=(1, 1, 2),
        seed=4,
    )
    final = initial.copy()
    symbols = final.get_chemical_symbols()
    symbols[0], symbols[1] = symbols[1], symbols[0]
    final.set_chemical_symbols(symbols)

    with pytest.raises(ValueError, match="identical chemical symbols"):
        BCCScrewDislocPeierlsBarrier(
            initial,
            final,
            Nreplica=5,
            working_dir=tmp_path,
        )


def test_non_equiatomic_composition_uses_exact_largest_remainder_counts():
    workflow = AlloyProperties(
        composition={"Nb": 0.6, "Mo": 0.4},
        calculator=AdditiveSpeciesCalculator({"Nb": -10.0, "Mo": -11.0}),
    )
    atoms = workflow.build_random_supercell(3.2, repetitions=(1, 1, 5), seed=42)

    symbols = atoms.get_chemical_symbols()
    assert symbols.count("Nb") == 6
    assert symbols.count("Mo") == 4


def test_mixing_enthalpy_uses_realized_composition():
    workflow = make_workflow()
    atoms = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=42)

    mixing_enthalpy = workflow.calculate_mixing_enthalpy(
        atoms,
        {"Nb": -10.0, "Mo": -11.0, "Ta": -12.0, "W": -13.0},
    )
    summary = workflow.calculate_simple_properties(
        atoms,
        {"Nb": -10.0, "Mo": -11.0, "Ta": -12.0, "W": -13.0},
    )

    assert mixing_enthalpy == pytest.approx(0.0)
    assert summary["mixing_enthalpy_eV_per_atom"] == pytest.approx(0.0)
    assert summary["volume_per_atom_A3"] == pytest.approx(atoms.get_volume() / len(atoms))


def test_alloy_eos_reports_parent_lattice_constant_not_supercell_length():
    target_a0 = 3.2
    repetitions = (2, 2, 2)
    target_volume = target_a0**3 * np.prod(repetitions)
    workflow = AlloyProperties(
        composition={"Nb": 1, "Mo": 1},
        calculator=VolumeWellCalculator(target_volume),
    )
    atoms = workflow.build_random_supercell(
        target_a0,
        repetitions=repetitions,
        seed=42,
    )

    _, _, a0_fit = workflow.calculate_equilibrium_lattice_constant_birch_murnaghan(
        atoms,
        vol_range=np.linspace(0.97, 1.03, 9),
    )

    assert a0_fit == pytest.approx(target_a0, rel=1e-3)


def test_simple_properties_can_be_saved_as_json(tmp_path):
    workflow = make_workflow(working_dir=tmp_path)
    atoms = workflow.build_random_supercell(3.2, repetitions=(1, 1, 2), seed=42)
    properties = workflow.calculate_simple_properties(atoms)

    output_path = workflow.save_simple_properties(properties)

    assert output_path == str(tmp_path / "alloy_properties.json")
    assert (tmp_path / "alloy_properties.json").is_file()


def test_vacancy_energy_uses_removed_species_chemical_potential():
    workflow = make_workflow(
        chemical_potentials={"Nb": -10.0, "Mo": -11.0, "Ta": -12.0, "W": -13.0}
    )
    atoms = workflow.build_random_supercell(3.2, repetitions=(2, 2, 2), seed=42)

    energy = workflow.calculate_vacancy_formation_energy(atoms, index=0, relax=False)

    assert energy == pytest.approx(0.0)


def test_vacancy_energy_requires_removed_species_chemical_potential():
    workflow = make_workflow()
    atoms = workflow.build_random_supercell(3.2, repetitions=(1, 1, 2), seed=42)

    with pytest.raises(ValueError, match="chemical potential"):
        workflow.calculate_vacancy_formation_energy(atoms, index=0, relax=False)


@pytest.mark.parametrize(
    "composition",
    [
        {},
        {"NotAnElement": 1.0},
        {"Nb": 0.0, "Mo": 1.0},
        {"Nb": -1.0, "Mo": 1.0},
    ],
)
def test_invalid_compositions_are_rejected(composition):
    with pytest.raises(ValueError):
        AlloyProperties(
            composition=composition,
            calculator=AdditiveSpeciesCalculator({"Nb": -10.0, "Mo": -11.0}),
        )
