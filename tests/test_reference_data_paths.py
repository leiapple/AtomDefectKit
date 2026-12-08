import json
from importlib import resources

import numpy as np
import pytest
from ase import Atoms

from atomdefectkit import StackingFaultWorkflow, TractionSeparationWorkflow
from atomdefectkit.data import (
    REFERENCE_KINDS,
    available_reference_materials,
    reference_file,
    reference_manifest,
    reference_path,
)
from atomdefectkit.materials import available_materials, get_material
from atomdefectkit.neb import PeierlsBarrier

PACKAGED = ["Mo", "Nb", "Ta", "V", "W"]


def test_every_packaged_bcc_metal_has_reference_data():
    assert available_reference_materials() == PACKAGED
    assert set(PACKAGED) <= set(available_materials())


@pytest.mark.parametrize("material", PACKAGED)
def test_manifest_lists_existing_files_and_every_file_is_listed(material):
    manifest = reference_manifest(material)
    folder = resources.files("atomdefectkit.data").joinpath(material)

    listed = {entry["file"] for entry in manifest["files"].values()}
    on_disk = {entry.name for entry in folder.iterdir() if entry.is_file()} - {"manifest.json"}
    assert listed == on_disk
    for key in manifest["files"]:
        assert any(key == kind or key.startswith(f"{kind}_") for kind in REFERENCE_KINDS), key
    assert manifest["material"] == material
    assert manifest["structure"] == get_material(material).structure


@pytest.mark.parametrize("material", PACKAGED)
def test_reference_files_resolve_for_every_kind(material):
    assert reference_file(material, "basic_properties").name == "basic_properties.json"
    assert reference_file(material, "stacking_fault", (1, -1, 0)).name == "stacking_fault_110.csv"
    assert reference_file(material, "stacking_fault", "112").name == "stacking_fault_112.csv"
    assert reference_file(material, "traction_separation", (1, 0, 0)).name == "traction_separation_100.csv"
    assert reference_file(material, "peierls_barrier").name == "peierls_barrier.dat"
    json.loads(reference_file(material, "basic_properties").read_text())


def test_missing_reference_data_returns_none():
    assert reference_file("Cu", "basic_properties") is None
    assert reference_file(None, "basic_properties") is None
    assert reference_file("V", "stacking_fault", "123") is None
    with pytest.raises(KeyError, match="Unknown reference-data kind"):
        reference_file("V", "not-a-kind")


def test_legacy_reference_path_maps_old_file_names():
    with pytest.warns(DeprecationWarning):
        assert reference_path("stacking_fault", "V_110.csv") == reference_file("V", "stacking_fault", "110")
    with pytest.warns(DeprecationWarning):
        assert reference_path("basic_properties", "dft_W.json") == reference_file("W", "basic_properties")
    with pytest.warns(DeprecationWarning):
        assert reference_path("traction_separation", "ts_Nb_110.csv") == reference_file(
            "Nb", "traction_separation", "110"
        )
    with pytest.warns(DeprecationWarning):
        assert reference_path("peierls_barrier", "Ta_bcc_VASP.csv") == reference_file("Ta", "peierls_barrier")


def test_stacking_fault_reference_curve_lookup_finds_repo_data(tmp_path):
    atoms = Atoms("V", positions=[[0.0, 0.0, 0.0]], cell=[1.0, 1.0, 1.0], pbc=True)
    workflow = StackingFaultWorkflow(atoms=atoms, calculator=None, formula="V", working_dir=tmp_path)

    assert workflow._reference_curve_path((1, -1, 0)) == reference_file("V", "stacking_fault", "110")
    assert workflow._reference_curve_path((1, 1, 2)) == reference_file("V", "stacking_fault", "112")


def test_stacking_fault_reference_can_be_named_explicitly(tmp_path):
    atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[1.0, 1.0, 1.0], pbc=True)
    workflow = StackingFaultWorkflow(atoms, None, formula="Cu", reference="W", working_dir=tmp_path)

    assert workflow._reference_curve_path((1, -1, 0)) == reference_file("W", "stacking_fault", "110")


def test_packaged_112_curves_are_stored_in_workflow_order(tmp_path):
    # The {112} curves used to be reversed at plot time; they are now stored
    # reversed, so the first point is the old last point and no reordering happens.
    curve = np.loadtxt(reference_file("V", "stacking_fault", "112"), delimiter=",")
    assert curve[0, 1] == pytest.approx(0.0033244680851066966)

    x_values, y_values = StackingFaultWorkflow._format_reference_curve(curve, (1, 1, 2))
    assert np.allclose(x_values, curve[:, 0])
    assert np.allclose(y_values, curve[:, 1] * 1000.0)


def test_peierls_reference_curve_lookup_finds_repo_data(tmp_path):
    atoms = Atoms("V", positions=[[0.0, 0.0, 0.0]], cell=[1.0, 1.0, 1.0], pbc=True)
    workflow = PeierlsBarrier(initial_config=atoms.copy(), final_config=atoms.copy(), working_dir=tmp_path)

    assert workflow._reference_barrier_path("V") == reference_file("V", "peierls_barrier")
    assert workflow._reference_barrier_path("Cu") is None


def test_traction_separation_reference_curve_lookup_finds_repo_data(tmp_path):
    atoms = Atoms("V2", positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], cell=[1.0, 1.0, 1.0], pbc=True)
    workflow = TractionSeparationWorkflow(atoms=atoms, calculator=None, surface_index=(1, 0, 0), working_dir=tmp_path)

    assert workflow._reference_curve_path() == reference_file("V", "traction_separation", "100")
