import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

import atomdefectkit
from atomdefectkit.b2 import (
    B2Crystal,
    B2Workflow,
    estimate_sinusoidal_peierls_stress,
)
from atomdefectkit.materials import B2, SlipSystem
from atomdefectkit.stacking_fault import StackingFaultCurve, StackingFaultWorkflow
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2, EV_PER_A3_TO_GPA


def test_b2_workflow_is_public_api():
    assert atomdefectkit.B2Workflow is B2Workflow


def test_b2_crystal_builds_ordered_sublattices():
    crystal = B2Crystal(("Ni", "Al"), lattice_constant=2.88)
    atoms = crystal.build((2, 1, 1))

    assert atoms.get_chemical_symbols() == ["Ni", "Al", "Ni", "Al"]
    assert np.array_equal(atoms.arrays["b2_sublattice"], [0, 1, 0, 1])
    assert np.allclose(atoms.cell.lengths(), [5.76, 2.88, 2.88])
    assert atoms.info["crystal_structure"] == "B2"


def test_b2_crystal_rejects_identical_species():
    with pytest.raises(ValueError, match="different species"):
        B2Crystal(("Ni", "Ni"), lattice_constant=2.88)


def test_slip_system_derives_second_in_plane_vector_and_burgers_length():
    slip = SlipSystem(
        plane=(0, 1, 1),
        direction=(1, 0, 0),
        translation_fraction=1.0,
    )

    assert slip.transverse_direction == (0, 1, -1)
    assert slip.burgers_magnitude(2.88) == pytest.approx(2.88)


def test_slip_direction_must_lie_in_plane():
    with pytest.raises(ValueError, match="must lie"):
        SlipSystem(plane=(1, 1, 0), direction=(1, 0, 0))


def test_peierls_stress_distinguishes_amplitude_from_full_barrier():
    amplitude_stress = estimate_sinusoidal_peierls_stress(
        1.0,
        line_length_angstrom=1.0,
        burgers_angstrom=1.0,
        energy_definition="amplitude",
    )
    barrier_stress = estimate_sinusoidal_peierls_stress(
        1.0,
        line_length_angstrom=1.0,
        burgers_angstrom=1.0,
        energy_definition="peak_to_valley",
    )

    assert amplitude_stress == pytest.approx(2.0 * np.pi * EV_PER_A3_TO_GPA)
    assert barrier_stress == pytest.approx(0.5 * amplitude_stress)


def test_b2_workflow_passes_crystallographic_gamma_line(monkeypatch, tmp_path):
    captured = {}

    class DummyStackingFault:
        def calculate(self, **kwargs):
            captured.update(kwargs)
            return StackingFaultCurve.from_arrays([0.0, 0.5, 1.0], np.array([0.0, 0.1, 0.0]) * EV_PER_A2_TO_J_PER_M2)

    workflow = B2Workflow(
        B2Crystal(("Ni", "Al"), lattice_constant=2.88),
        calculator=Calculator(),
        working_dir=tmp_path,
    )
    monkeypatch.setattr(
        workflow.properties,
        "create_stacking_fault_workflow",
        lambda **kwargs: DummyStackingFault(),
    )
    slip = SlipSystem(
        plane=(0, 1, 1),
        direction=(1, 0, 0),
        name="011_100",
    )

    energies = workflow.calculate_gamma_line(slip, write_xyz=False)

    # Gamma lines are in J/m^2, like every other stacking-fault curve.
    assert energies == pytest.approx(np.array([0.0, 0.1, 0.0]) * EV_PER_A2_TO_J_PER_M2)
    assert captured["direction"] == (1, 0, 0)
    assert captured["transverse_direction"] == (0, 1, -1)
    assert captured["plane"] == (0, 1, 1)
    assert captured["translation"] == pytest.approx(2.88)
    assert captured["fix_normal"] is False
    assert np.allclose(captured["initial_shift"], 0.0)


def test_combined_gamma_line_plot_writes_csv_and_figure(tmp_path):
    workflow = B2Workflow(
        B2Crystal(("Ni", "Al"), lattice_constant=2.88),
        calculator=Calculator(),
        working_dir=tmp_path,
    )

    figure = workflow.plot_gamma_lines(
        {
            "{011}<100>": [0.0, 0.10, 0.0],
            "{1-10}<111>": [0.0, 0.08, 0.04, 0.08, 0.0],
        }
    )

    data = pd.read_csv(tmp_path / "gamma_lines" / "b2_gamma_lines.csv")
    assert len(data) == 8
    assert set(data["slip_system"]) == {"{011}<100>", "{1-10}<111>"}
    assert figure == str(tmp_path / "gamma_lines" / "b2_gamma_lines.png")
    assert (tmp_path / "gamma_lines" / "b2_gamma_lines.png").is_file()


def test_offset_gamma_path_retains_absolute_reference(monkeypatch, tmp_path):
    captured = {}

    class DummyStackingFault:
        def calculate(self, **kwargs):
            captured.update(kwargs)
            return StackingFaultCurve.from_arrays([0.0, 0.5, 1.0], np.array([0.08, 0.04, 0.08]) * EV_PER_A2_TO_J_PER_M2)

    workflow = B2Workflow(B2Crystal(("Al", "Ni"), 2.88),
                          calculator=Calculator(), working_dir=tmp_path)
    monkeypatch.setattr(workflow.properties, "create_stacking_fault_workflow",
                        lambda **kwargs: DummyStackingFault())
    energies = workflow.calculate_gamma_line(
        SlipSystem((1, 1, 0), (-1, 1, 0), name="110_transverse"),
        initial_translation=(0, 0, 0.5),
    )
    assert np.allclose(captured["initial_shift"], [0, 1.44, 0])
    workflow.plot_gamma_lines({"transverse": energies})
    data = pd.read_csv(tmp_path / "gamma_lines" / "b2_gamma_lines.csv")
    assert np.allclose(data.energy_J_per_m2, np.array([0.08, 0.04, 0.08]) * EV_PER_A2_TO_J_PER_M2)


def test_shifted_stacking_fault_uses_unfaulted_reference_in_j_per_m2(monkeypatch, tmp_path):
    class LinearEnergyCalculator(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] = float(atoms.positions[:, 0].sum())

    atoms = Atoms("AlNiAlNi", positions=[[0, 0, z] for z in range(4)],
                  cell=[2, 2, 4], pbc=True)
    calculator = LinearEnergyCalculator()
    workflow = StackingFaultWorkflow(atoms, calculator, working_dir=tmp_path)
    monkeypatch.setattr("atomdefectkit.stacking_fault.cut", lambda *args, **kwargs: atoms.copy())
    monkeypatch.setattr("atomdefectkit.stacking_fault.rotate", lambda *args, **kwargs: None)

    def attach_calculator(structure, **kwargs):
        structure.calc = calculator
        return structure

    monkeypatch.setattr(workflow, "_relax", attach_calculator)
    energies = workflow.calculate(
        direction=(1, 0, 0), transverse_direction=(0, 1, 0), plane=(0, 0, 1), translation=1.0,
        n_points=2, initial_shift=(0.4, 0, 0), write_xyz=False,
    ).energies
    # Two shifted atoms, area=4 A^2: retain the initial fault's 0.2 eV/A^2.
    assert np.allclose(energies, np.array([0.2, 0.45, 0.7]) * EV_PER_A2_TO_J_PER_M2)


def test_b2_peierls_barrier_divides_by_dislocation_count(tmp_path):
    from ase.calculators.emt import EMT
    from ase.io import write

    from atomdefectkit.b2 import B2PeierlsBarrier

    initial = Atoms("Ni2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6] * 3, pbc=True)
    final = initial.copy()
    workflow = B2PeierlsBarrier(initial, final, EMT(), label="EMT", n_images=3,
                                working_dir=tmp_path, dislocation_count=4)
    images = []
    for shift in (0.0, 0.1, 0.0):
        image = initial.copy()
        image.positions[0, 0] += shift
        images.append(image)
    write(workflow.path("neb.traj"), images)

    result = workflow.plot_barrier("NiAl")
    profile = workflow.barrier_profile()

    assert result.label == "EMT"
    assert np.allclose(result.energies_mev, profile.relative_energy_per_dislocation_eV * 1000)
    assert np.allclose(profile.relative_total_energy_eV / 4, profile.relative_energy_per_dislocation_eV)
    assert (tmp_path / "peierls_barrier.csv").is_file()
    assert (tmp_path / "peierls_barrier.png").is_file()


def test_b2_crystal_uses_the_b2_prototype():
    crystal = B2Crystal(("Ni", "Al"), 2.88)
    material = crystal.to_material()

    assert material.prototype is B2
    assert material.formula == "NiAl"
    built = material.build()
    assert built.get_chemical_symbols() == crystal.build().get_chemical_symbols()
    assert np.array_equal(built.arrays["b2_sublattice"], [0, 1])
    assert set(B2.stacking_faults) == {"{011}<100>", "{1-10}<111>"}


def test_core_energy_cell_reaches_past_the_paper_core_radius():
    """Quick monopole cells leave radii beyond r_core, also for CoTi a<111> (r_core 36 and 31 A)."""
    from atomdefectkit.dislocation import QUICK_RADIUS

    margin = B2Workflow.CORE_ENERGY_MARGIN_A
    for material, dislocation, r_core in (
        ("CoTi", "edge_-111_110", 36.0),
        ("CoTi", "screw_-111_110", 31.0),
    ):
        cell = B2Workflow.core_energy_cell(material, dislocation)
        assert cell["radius"] == pytest.approx(r_core + margin)
        assert cell["radius"] - 5.0 >= r_core + 6.0
    assert B2Workflow.core_energy_cell("CoTi", "edge_-111_110")["radius"] >= 48.0
    # Small cores keep the 40 A quick cell; an explicit core_radius also sets the size.
    assert B2Workflow.core_energy_cell("NiAl", "edge_001_110")["radius"] == QUICK_RADIUS
    assert B2Workflow.core_energy_cell("NiAl", "edge_001_110", core_radius=40.0)["radius"] == 52.0
    # The paper cell (28 nm) is not changed.
    paper = B2Workflow.core_energy_cell("CoTi", "edge_-111_110", paper_cell=True)
    assert paper["radius"] == pytest.approx(280.0)


def test_core_energy_cell_line_periods(tmp_path):
    """``line_periods=1`` gives one line period and a third of the atoms for the a<111> edge."""
    from atomdefectkit.dislocation import DislocationMonopole
    from atomdefectkit.materials import get_material

    material, a0 = get_material("NiAl"), 2.8318
    cij = np.zeros((6, 6))
    cij[:3, :3] = 143.96
    cij[range(3), range(3)] = 198.11
    cij[range(3, 6), range(3, 6)] = 121.96

    built = {}
    for periods in (None, 1):
        cell = B2Workflow.core_energy_cell("NiAl", "edge_-111_110", line_periods=periods)
        assert ("line_repeats" in cell) == (periods is not None)
        cell["radius"] = 12.0  # small, only the line length matters here
        monopole = DislocationMonopole(material, a0, cij, None, "edge_-111_110", working_dir=tmp_path)
        built[periods] = monopole.build(**cell)
    assert built[1].cell[2, 2] == pytest.approx(a0 * np.sqrt(6.0))
    assert len(built[None]) == 3 * len(built[1])
