"""End-to-end smoke tests that run the workflows with ASE's fast EMT calculator.

EMT only covers FCC metals, so these tests check that the workflows run and
return sensible values, not that BCC physics is reproduced.
"""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties, StackingFaultWorkflow, TractionSeparationWorkflow
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.neb import PeierlsBarrier


@pytest.fixture
def cu_workflow(tmp_path):
    return BasicProperties(calculator=EMT(), working_dir=tmp_path)


def test_lattice_constant_from_relax_and_eos_agree(cu_workflow):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)

    a0_relax = cu_workflow.calculate_equilibrium_a0_relax(atoms.copy(), fmax=1e-4)
    _, _, a0_eos = cu_workflow.calculate_equilibrium_a0_birch_murnaghan(
        atoms.copy(), scales=np.linspace(0.97, 1.03, 15)
    )

    assert a0_relax == pytest.approx(3.59, abs=0.02)
    assert a0_eos == pytest.approx(a0_relax, abs=2e-3)


def test_eos_lattice_constant_does_not_depend_on_supercell_size(cu_workflow):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    scales = np.linspace(0.97, 1.03, 15)

    _, _, a0_unit = cu_workflow.calculate_equilibrium_a0_birch_murnaghan(atoms, scales=scales)
    _, _, a0_super = cu_workflow.calculate_equilibrium_a0_birch_murnaghan(
        atoms.repeat((2, 2, 2)), scales=scales
    )

    assert a0_super == pytest.approx(2 * a0_unit, rel=1e-6)


def test_surface_and_vacancy_energies_are_physical(cu_workflow):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)

    gamma_100 = cu_workflow.calculate_surface_energy(atoms.copy(), (1, 0, 0), vacuum=8, n_layers=4)
    gamma_111 = cu_workflow.calculate_surface_energy(atoms.copy(), (1, 1, 1), vacuum=8, n_layers=4)
    e_vac = cu_workflow.calculate_vacancy_formation_energy(atoms, supercell=(2, 2, 2))

    # FCC close-packed (111) is the lowest-energy surface.
    assert 0.5 < gamma_111 < gamma_100 < 3.0
    assert 0.5 < e_vac < 2.0


def test_stacking_fault_returns_a_labelled_curve_and_writes_no_text_or_figures(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    workflow = StackingFaultWorkflow(atoms, EMT(), material="Cu", label="EMT", working_dir=tmp_path)
    kwargs = dict(
        direction=(1, 0, 0), transverse_direction=(0, 1, 0), plane=(0, 0, 1),
        translation=0.5, n_layers=6, n_points=2, write_xyz=False,
    )

    curve = workflow.calculate(**kwargs)

    assert curve.label == "EMT"
    assert np.allclose(curve.reaction_coordinate, [0.0, 0.5, 1.0])
    assert curve.energies[0] == 0.0
    assert not list(tmp_path.glob("*.out")) and not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.txt"))


def test_stacking_fault_accepts_deprecated_argument_names(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    with pytest.warns(DeprecationWarning, match="formula"):
        workflow = StackingFaultWorkflow(atoms, EMT(), formula="Cu", info="EMT", working_dir=tmp_path)
    with pytest.warns(DeprecationWarning, match="num_steps"):
        curve = workflow.calculate(
            a=(1, 0, 0), b=(0, 1, 0), miller=(0, 0, 1), distance=0.5, layers=6, num_steps=2, write_xyz=False
        )
    assert curve.label == "EMT"
    assert len(curve.energies) == 3


def test_pure_traction_separation_runs(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    workflow = TractionSeparationWorkflow(
        atoms, EMT(), miller=(1, 0, 0), repeat=(1, 1, 8), working_dir=tmp_path
    )

    results = workflow.run_pure_separation(
        separations=np.linspace(0.0, 4.0, 9), write_xyz=False, cell_optimizer="FIRE"
    )

    assert results.sigma_max_gpa > 0.0
    assert results.surface_energy_j_per_m2 > 0.0
    assert len(results.tractions) == 9
    with pytest.warns(DeprecationWarning, match="Dictionary access"):
        assert np.array_equal(results["traction"], results.tractions)

    csv_path = workflow.save_pure_separation(results, tmp_path / "traction_separation_100.csv")
    figure = workflow.plot_pure_separation(results)
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    assert np.allclose(data["traction"], results.tractions)
    assert figure.endswith("pure_traction_separation.png")


def test_odd_hydrogen_count_is_rejected(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    workflow = TractionSeparationWorkflow(atoms, EMT(), miller=(1, 0, 0), working_dir=tmp_path)

    with pytest.raises(ValueError, match="n_adsorbates must be even"):
        workflow.add_adsorbates(atoms, 3, [], [])


def test_neb_pbc_unwrap_matches_brute_force_search():
    rng = np.random.default_rng(0)
    cell = np.array([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [0.0, 0.0, 2.8]])
    initial = Atoms("Nb20", scaled_positions=rng.random((20, 3)), cell=cell, pbc=True)
    final = initial.copy()
    final.positions += rng.normal(scale=0.3, size=(20, 3))
    final.wrap()

    unwrapped = PeierlsBarrier._fix_pbc_issues(initial, final)

    expected = final.get_positions()
    for i, vec in enumerate(final.positions - initial.positions):
        shifts = [np.array([a, b, c]) @ cell for a, b, c in np.ndindex(3, 3, 3)]
        shifts = [shift - cell.sum(axis=0) for shift in shifts]
        expected[i] += min(shifts, key=lambda shift: np.linalg.norm(vec + shift))
    assert np.allclose(unwrapped, expected)


def test_benchmark_rejects_unknown_steps(cu_workflow):
    with pytest.raises(ValueError, match="Unknown benchmark step 'not-a-step'"):
        run_benchmark(cu_workflow, "Nb", steps=["basic", "not-a-step"])


def test_benchmark_basic_step_runs_end_to_end(tmp_path):
    # EMT has no BCC parameters, so this only checks that the pipeline runs.
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)

    results = run_benchmark(workflow, "Cu", initial_a0=2.87, label="EMT", steps=["basic"])

    saved = json.loads((tmp_path / "basic_properties.json").read_text())
    summary = json.loads((tmp_path / "results.json").read_text())
    assert results["basic"]["a0"] > 0.0
    assert "inter_100_formation_energy" in saved
    assert (tmp_path / "figures" / "basic_properties.png").is_file()
    assert (tmp_path / "logs" / "basic" / "relax_box.log").is_file()
    assert summary["steps"] == ["basic"] and summary["label"] == "EMT"
    assert summary["results"]["basic"]["C11"] == saved["C11"]
    assert "atoms" not in summary["results"]["basic"]
    # No DFT comparison is made by the benchmark.
    assert not list(tmp_path.rglob("comparison*"))


def test_benchmark_without_plots_writes_no_figures(tmp_path):
    # A bare ASE calculator works as well as a BasicProperties workflow.
    run_benchmark(EMT(), "Cu", initial_a0=2.87, steps=["basic"], plot=False, working_dir=tmp_path,
                  step_options={"basic": {"eos_scales": (0.97, 1.03, 7)}})

    assert not (tmp_path / "figures").exists()
    assert len(json.loads((tmp_path / "basic_properties.json").read_text())["volumes"]) == 7


def test_coverage_scan_averages_random_site_arrangements(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    workflow = TractionSeparationWorkflow(
        atoms, EMT(), miller=(1, 0, 0), repeat=(2, 1, 6), working_dir=tmp_path, adsorbate="H",
        adsorption_sites=[(0.5, 0.5, 1.0, "top"), (0.5, 0.5, 0.0, "bottom")],
    )

    results = workflow.run_adsorbate_separation(
        [0, 2], np.linspace(0.0, 3.0, 4), seeds=(0, 1, 2, 3), write_xyz=False, cell_optimizer="FIRE"
    )

    assert results["coverages"] == [0, 2] and results["adsorbate"] == "H"
    # Coverage 0 has one arrangement; 2 adsorbates on 2 sites per surface have up to 4.
    assert results["seeds_run"][0] == [0]
    assert 1 < len(results["seeds_run"][2]) <= 4
    assert len(results["ts_data"][2]["ys"]) == len(results["seeds_run"][2])
    assert np.all(results["std_ts"][0] == 0.0)
    assert all(gamma > 0.0 for gamma in results["gamma_data"].values())
    for name in ("TS_curves_with_effective_coverage.txt", "surface_energy_from_TS_all_seeds.txt",
                 "theta_sigma_max.txt", "ts_curves_colorbar_effcov.png", "surface_energy_bar_theta.png",
                 "theta_vs_sigma_max.png", "fire_relax_H2_seed0.log"):
        assert (tmp_path / name).exists(), name


def test_choose_sites_is_reproducible_and_rejects_too_many():
    sites = [{"pos": np.zeros(3)}] * 4
    choose = TractionSeparationWorkflow._choose_sites
    assert choose(4, sites, sites, np.random.default_rng(7)) == choose(4, sites, sites, np.random.default_rng(7))
    assert choose(4, sites, sites) == ((0, 1), (0, 1))
    with pytest.raises(ValueError, match="sites per surface"):
        choose(10, sites, sites)


def test_old_hydrogen_names_still_work(tmp_path):
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    workflow = TractionSeparationWorkflow(atoms, EMT(), miller=(1, 0, 0), working_dir=tmp_path)
    sites = [{"pos": np.zeros(3)}]
    with pytest.warns(DeprecationWarning, match="add_adsorbates"):
        decorated = workflow.add_hydrogen_sites(atoms, 2, sites, sites)
    assert decorated.get_chemical_symbols().count("H") == 2
