"""Tests for the materials layer: prototypes, the registry, and structure-independent workflows."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties
from atomdefectkit.b2 import B2Crystal, B2SlipSystem
from atomdefectkit.benchmarks import (
    BCC_INTERSTITIALS,
    BCC_PHONON_PATH,
    BCC_SPECIAL_POINTS,
    BCC_STACKING_FAULTS,
    BCC_TS_SURFACES,
    run_benchmark,
)
from atomdefectkit.materials import (
    B2,
    BCC,
    MATERIAL_REGISTRY,
    CrystalPrototype,
    InterstitialSite,
    Material,
    PhononPath,
    SlipSystem,
    available_materials,
    bcc_material,
    get_material,
    register_material,
    resolve_material,
)
from atomdefectkit.neb import BCCScrewDislocPeierlsBarrier, PeierlsBarrier
from atomdefectkit.screw import BCCScrewDislocation, ScrewDislocation
from atomdefectkit.traction_separation import TractionSeparationWorkflow


@pytest.fixture
def clean_registry():
    saved = dict(MATERIAL_REGISTRY)
    yield
    MATERIAL_REGISTRY.clear()
    MATERIAL_REGISTRY.update(saved)


def _build_fcc(species, a0):
    return bulk(species[0], "fcc", a=a0, cubic=True)


FCC = CrystalPrototype(
    name="fcc",
    builder=_build_fcc,
    interstitials={"octahedral": InterstitialSite(position=(0.5, 0.0, 0.0))},
    defect_supercell=(2, 2, 2),
    surfaces=((1, 1, 1),),
    phonon=PhononPath(
        special_points={"G": (0, 0, 0), "X": (0.5, 0, 0.5), "L": (0.5, 0.5, 0.5)},
        path=(("G", "X"), ("G", "L")),
        supercell=(2, 2, 2),
    ),
)


def test_packaged_bcc_metals_are_registered():
    assert {"V", "Nb", "Ta", "Mo", "W"} <= set(available_materials())
    tungsten = get_material("w")
    assert tungsten.prototype is BCC
    assert tungsten.initial_a0 == 3.185
    with pytest.raises(KeyError, match="Unknown material 'Unobtainium'"):
        get_material("Unobtainium")


def test_bcc_prototype_matches_previous_hard_coded_values():
    # Values that were hard-coded in benchmarks.py, screw.py and neb.py before the materials layer.
    assert BCC_INTERSTITIALS == {
        "octahedral": {"position": [0.5, 0.5, 0.0], "dumbbell": False},
        "tetrahedral": {"position": [0.25, 0.5, 0.0], "dumbbell": False},
        "inter_100": {"position": [[0.5, 0.5, 0.2], [0.5, 0.5, 0.8]], "dumbbell": True},
        "inter_110": {"position": [[0.3, 0.3, 0.5], [0.7, 0.7, 0.5]], "dumbbell": True},
        "inter_111": {"position": [[0.33, 0.33, 0.33], [0.7, 0.7, 0.7]], "dumbbell": True},
    }
    assert BCC_SPECIAL_POINTS == {
        "G": (0.0, 0.0, 0.0),
        "H": (0.5, -0.5, 0.5),
        "N": (0.0, 0.0, 0.5),
        "P": (0.25, 0.25, 0.25),
    }
    assert BCC_PHONON_PATH == [["N", "G", "H", "P", "G"]]
    assert BCC_STACKING_FAULTS == {
        "110": {"a": (1, 1, -1), "b": (1, 1, 2), "miller": (1, -1, 0), "layers": 30},
        "112": {"a": (1, 1, -1), "b": (-1, 1, 0), "miller": (1, 1, 2), "layers": 40},
    }
    assert BCC_TS_SURFACES == [(1, 0, 0), (1, 1, 0)]
    assert BCC.surfaces == ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2))
    a0 = 3.2
    assert BCC.stacking_faults["110"].translation_distance(a0) == pytest.approx(a0 / 2)
    assert BCC.screw.burgers_magnitude(a0) == pytest.approx(a0 * np.sqrt(3) / 2)
    assert BCC.screw.peierls_distance(a0) == pytest.approx(a0 * np.sqrt(6) / 3)
    assert BCC.screw.shift == (0.0, 0.66666666666667, 0.0)


def test_material_validates_species_and_lattice_constant():
    with pytest.raises(ValueError, match="needs 1 species"):
        Material("NiAl", ("Ni", "Al"), BCC, 2.9)
    with pytest.raises(ValueError, match="Unknown chemical symbol"):
        Material("Xx", ("Xx",), BCC, 2.9)
    with pytest.raises(ValueError, match="initial_a0"):
        Material("W", ("W",), BCC, -1.0)


def test_register_material_rejects_conflicting_duplicates(clean_registry):
    chromium = register_material(Material("Cr", ("Cr",), BCC, 2.88))
    assert get_material("CR") is chromium
    register_material(Material("Cr", ("Cr",), BCC, 2.88))  # identical: no error
    with pytest.raises(ValueError, match="already registered"):
        register_material(Material("Cr", ("Cr",), BCC, 2.90))
    assert register_material(Material("Cr", ("Cr",), BCC, 2.90), overwrite=True).initial_a0 == 2.90


def test_resolve_material_handles_ids_symbols_and_overrides(clean_registry):
    assert resolve_material("Nb") is get_material("Nb")
    assert resolve_material("Nb", 3.3).initial_a0 == 3.3
    assert resolve_material(get_material("Nb"), 3.3).initial_a0 == 3.3
    copper = resolve_material("Cu", 2.87)
    assert copper.prototype is BCC and copper.species == ("Cu",)
    with pytest.raises(ValueError, match="pass initial_a0"):
        bcc_material("Cu")
    register_material(Material("CuFCC", ("Cu",), FCC, 3.6))
    assert resolve_material("cufcc").prototype is FCC


def test_b2_crystal_uses_the_b2_prototype():
    crystal = B2Crystal(("Ni", "Al"), 2.88)
    material = crystal.to_material()

    assert material.prototype is B2
    assert material.formula == "NiAl"
    built = material.build()
    assert built.get_chemical_symbols() == crystal.build().get_chemical_symbols()
    assert np.array_equal(built.arrays["b2_sublattice"], [0, 1])
    assert B2SlipSystem is SlipSystem
    assert set(B2.stacking_faults) == {"{011}<100>", "{1-10}<111>"}


def test_screw_workflow_needs_a_screw_geometry(tmp_path):
    material = B2Crystal(("Ni", "Al"), 2.88).to_material()
    with pytest.raises(ValueError, match="defines no screw-dislocation geometry"):
        ScrewDislocation(material, 2.88, np.eye(6), calculator=None, working_dir=tmp_path)

    legacy = BCCScrewDislocation("W", 3.16, np.eye(6) * 100, calculator=None, working_dir=tmp_path)
    assert legacy.material is not None and legacy.geometry is BCC.screw
    assert np.allclose(legacy.peierls_offset(), [3.16 * np.sqrt(6) / 3, 0, 0])


def test_peierls_barrier_accepts_deprecated_argument_names(tmp_path):
    atoms = Atoms("W", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=True)
    calc = EMT()
    with pytest.warns(DeprecationWarning, match="Nreplica"):
        neb = PeierlsBarrier(atoms, atoms.copy(), calc=calc, Nreplica=5, working_dir=tmp_path)

    assert neb.calculator is calc
    assert neb.n_images == 5 and neb.Nreplica == 5
    assert BCCScrewDislocPeierlsBarrier is PeierlsBarrier


def test_traction_separation_adsorbate_is_configurable(tmp_path):
    slab = Atoms("W2", positions=[[0, 0, 1.0], [0, 0, 5.0]], cell=[3, 3, 6], pbc=True)
    workflow = TractionSeparationWorkflow(slab, None, adsorbate="O", working_dir=tmp_path)
    sites = [{"pos": np.array([0.0, 0.0, 2.0])}, {"pos": np.array([0.0, 0.0, 4.0])}]

    decorated = workflow.add_hydrogen_sites(slab, 2, sites[:1], sites[1:])

    assert decorated.get_chemical_symbols().count("O") == 2
    assert TractionSeparationWorkflow.count_surface_H(decorated, z_tol=1.6, adsorbate="O") == (1, 1)
    assert TractionSeparationWorkflow.count_surface_H(decorated, z_tol=1.6) == (0, 0)


def test_save_properties_reports_per_atom_values_and_generic_defects(tmp_path):
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    cij = np.eye(6) * 100.0

    path = workflow.save_properties(
        volumes=[40.0, 48.0],
        energies=[-16.0, -20.0],
        Cij=cij,
        surface_energy=[1.5],
        point_defects={"octahedral": 3.0, "vacancy": 1.0},
        miller_indices_list=[(1, 1, 1)],
        atoms_per_cell=4,
        save_name="props.json",
    )

    data = json.loads(open(path, encoding="utf-8").read())
    assert data["volumes"] == [10.0, 12.0]
    assert data["energies"] == [-4.0, -5.0]
    assert data["Cij"] == cij.tolist()
    assert list(k for k in data if k.endswith("_formation_energy")) == [
        "vacancy_formation_energy",
        "octahedral_formation_energy",
    ]


def test_save_properties_keeps_legacy_keywords_and_rejects_typos(tmp_path):
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    path = workflow.save_properties([2.0], [-2.0], np.eye(6), [1.0], vacancy_formation_energy=2.5,
                                    miller_indices_list=[(1, 0, 0)])
    data = json.loads(open(path, encoding="utf-8").read())
    assert data["volumes"] == [1.0]  # default: two-atom BCC cell
    assert data["vacancy_formation_energy"] == 2.5

    with pytest.raises(TypeError, match="unexpected keyword"):
        workflow.save_properties([1.0], [1.0], np.eye(6), [1.0], vacancy_energy=2.5)
    with pytest.raises(TypeError, match="point_defects must be a mapping"):
        workflow.save_properties([1.0], [1.0], np.eye(6), [1.0], 2.5)


def test_basic_properties_plot_tolerates_defects_missing_from_other_datasets(tmp_path):
    from atomdefectkit.data import reference_file
    from atomdefectkit.plotting import plot_basic_properties

    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    path = workflow.save_properties(
        np.linspace(26, 28, 5), -np.linspace(16, 17, 5), np.eye(6), [2.4, 2.3],
        point_defects={"vacancy": 2.5, "crowdion": 3.0},
        miller_indices_list=[(1, 0, 0), (2, 1, 0)],
    )

    figure = plot_basic_properties({"EMT": path, "DFT": reference_file("V", "basic_properties")},
                                   tmp_path / "comparison.pdf")

    assert (tmp_path / "comparison.pdf").is_file() and figure.endswith("comparison.pdf")


def test_run_benchmark_works_for_a_new_prototype_without_code_changes(tmp_path, clean_registry):
    copper = register_material(Material("Cu", ("Cu",), FCC, 3.6))
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)

    results = run_benchmark(
        workflow, "Cu", label="EMT", steps=["basic", "phonon", "stacking_fault", "traction_separation", "screw"]
    )

    saved = json.loads((tmp_path / "basic_properties.json").read_text())
    a0 = results["basic"]["a0"]
    assert a0 == pytest.approx(3.59, abs=0.02)
    # Four atoms in the conventional FCC cell: volumes are per atom, about a0^3/4.
    assert min(saved["volumes"]) < a0**3 / 4 < max(saved["volumes"])
    assert set(k for k in saved if k.endswith("_formation_energy")) == {
        "vacancy_formation_energy",
        "octahedral_formation_energy",
    }
    assert list(saved["surface_energies"]) == ["(1, 1, 1)"]
    assert (tmp_path / "phonon_bands.json").is_file()
    assert (tmp_path / "figures" / "phonon_dispersion.png").is_file()
    # The prototype defines no slip systems, traction surfaces or screw geometry.
    for step in ("stacking_fault", "traction_separation", "screw"):
        assert "skipped" in results[step]
    summary = json.loads((tmp_path / "results.json").read_text())
    assert summary["material"] == copper.id
    assert summary["results"]["phonon"]["file"] == "phonon_bands.json"
