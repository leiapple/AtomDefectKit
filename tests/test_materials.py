"""Tests for the materials layer: prototypes, the registry and materials in the benchmark."""

import json

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.materials import (
    BCC,
    MATERIAL_REGISTRY,
    CrystalPrototype,
    InterstitialSite,
    Material,
    PhononPath,
    available_materials,
    bcc_material,
    get_material,
    register_material,
    resolve_material,
)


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
    sites = {
        name: (site.position, site.dumbbell) for name, site in BCC.interstitials.items()
    }
    assert sites == {
        "octahedral": ((0.5, 0.5, 0.0), False),
        "tetrahedral": ((0.25, 0.5, 0.0), False),
        "inter_100": (((0.5, 0.5, 0.2), (0.5, 0.5, 0.8)), True),
        "inter_110": (((0.3, 0.3, 0.5), (0.7, 0.7, 0.5)), True),
        "inter_111": (((0.33, 0.33, 0.33), (0.7, 0.7, 0.7)), True),
    }
    assert dict(BCC.phonon.special_points) == {
        "G": (0.0, 0.0, 0.0),
        "H": (0.5, -0.5, 0.5),
        "N": (0.0, 0.0, 0.5),
        "P": (0.25, 0.25, 0.25),
    }
    assert BCC.phonon.path == (("N", "G", "H", "P", "G"),)
    slips = {
        label: (slip.direction, slip.transverse_direction, slip.plane, slip.layers)
        for label, slip in BCC.stacking_faults.items()
    }
    assert slips == {
        "110": ((1, 1, -1), (1, 1, 2), (1, -1, 0), 30),
        "112": ((1, 1, -1), (-1, 1, 0), (1, 1, 2), 40),
    }
    assert BCC.traction_surfaces == ((1, 0, 0), (1, 1, 0))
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
        resolve_material("Cu", structure="bcc")
    with pytest.warns(DeprecationWarning, match="resolve_material"):
        assert bcc_material("Nb") is get_material("Nb")
    register_material(Material("CuFCC", ("Cu",), FCC, 3.6))
    assert resolve_material("cufcc").prototype is FCC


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
