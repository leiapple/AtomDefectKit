import json
from importlib import resources

import numpy as np
import pytest
from ase import Atoms

from atomdefectkit import StackingFaultCurve, StackingFaultWorkflow, TractionSeparationWorkflow
from atomdefectkit.data import (
    REFERENCE_KINDS,
    available_reference_materials,
    reference_file,
    reference_manifest,
)
from atomdefectkit.materials import available_materials, get_material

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
    assert reference_file(material, "peierls_barrier").name == "peierls_barrier.csv"
    json.loads(reference_file(material, "basic_properties").read_text())


def test_missing_reference_data_returns_none():
    assert reference_file("Cu", "basic_properties") is None
    assert reference_file(None, "basic_properties") is None
    assert reference_file("V", "stacking_fault", "123") is None
    with pytest.raises(KeyError, match="Unknown reference-data kind"):
        reference_file("V", "not-a-kind")


def test_packaged_112_curves_are_stored_in_workflow_order():
    # The {112} curves used to be reversed at plot time; they are now stored
    # reversed, so the first point is the old last point and no reordering happens.
    curve = StackingFaultCurve.from_csv(reference_file("V", "stacking_fault", "112"))
    assert curve.energies[0] == pytest.approx(0.0033244680851066966)


def test_stacking_fault_curve_csv_round_trip_uses_reference_columns(tmp_path):
    curve = StackingFaultCurve.from_arrays([0.0, 0.5, 1.0], [0.0, 1.2, 0.1], label="Model")

    path = curve.to_csv(tmp_path / "stacking_fault_110.csv")
    loaded = StackingFaultCurve.from_csv(path, label="Model")

    assert (tmp_path / "stacking_fault_110.csv").read_text().splitlines()[0] == "reaction_coordinate,energy_J_per_m2"
    assert np.allclose(loaded.reaction_coordinate, curve.reaction_coordinate)
    assert np.allclose(loaded.energies, curve.energies)
    assert loaded.label == "Model"


@pytest.mark.parametrize(
    "workflow",
    [
        lambda atoms, tmp: StackingFaultWorkflow(atoms, None, working_dir=tmp),
        lambda atoms, tmp: TractionSeparationWorkflow(atoms, None, surface_index=(1, 0, 0), working_dir=tmp),
    ],
)
def test_workflows_no_longer_look_up_reference_data(workflow, tmp_path):
    atoms = Atoms("V", positions=[[0.0, 0.0, 0.0]], cell=[1.0, 1.0, 1.0], pbc=True)
    instance = workflow(atoms, tmp_path)
    assert not hasattr(instance, "_reference_curve_path")
    assert not hasattr(instance, "reference")


def test_reference_columns_match_the_result_classes_and_packaged_files():
    from atomdefectkit.data import REFERENCE_COLUMNS
    from atomdefectkit.results import PeierlsBarrierResult, StackingFaultCurve, TractionSeparationResult

    assert REFERENCE_COLUMNS["stacking_fault"] == StackingFaultCurve.CSV_COLUMNS
    assert REFERENCE_COLUMNS["traction_separation"] == TractionSeparationResult.CSV_COLUMNS
    assert REFERENCE_COLUMNS["peierls_barrier"] == PeierlsBarrierResult.CSV_COLUMNS
    for material in PACKAGED:
        manifest = reference_manifest(material)
        for key, entry in manifest["files"].items():
            kind = next((k for k in REFERENCE_COLUMNS if key.startswith(k)), None)
            if kind is not None:
                assert tuple(entry["columns"]) == REFERENCE_COLUMNS[kind], (material, key)
