import os
import sys
import types

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import atomdefectkit
from atomdefectkit.models import dpa


def test_dpa_metadata_defaults_to_dpa4_neo():
    metadata = atomdefectkit.available_model_metadata()["dpa"]

    assert metadata["model_name"]["default"] == "DPA4-Neo-OMat24-v20260805"
    assert metadata["model_name"]["default"] in metadata["model_name"]["choices"]


def test_dpa_model_name_is_case_insensitive():
    assert dpa.resolve_dpa_model_name("dpa-3.3-1m") == "DPA-3.3-1M"
    with pytest.raises(ValueError, match="Unknown DPA model"):
        dpa.resolve_dpa_model_name("DPA-42")


def test_extra_dpa_sources_are_selectable_and_pinned():
    for name, source in dpa.EXTRA_DPA_SOURCES.items():
        assert name in dpa.PRETRAINED_DPA_MODELS
        assert all(url.startswith("https://") for url in source["urls"])
        assert len(source["sha256"]) == 64


def test_load_dpa_reports_missing_model_file(tmp_path):
    with pytest.raises(ValueError, match="DPA model file not found"):
        atomdefectkit.load_model("dpa", {"model_path": str(tmp_path / "missing.pt")}, device="cpu")


def test_deepmd_device_sets_and_restores_environment(monkeypatch):
    monkeypatch.setenv("DEVICE", "original")
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    with dpa._deepmd_device("cuda:2"):
        assert (os.environ["DEVICE"], os.environ["LOCAL_RANK"]) == ("cuda", "2")
    assert os.environ["DEVICE"] == "original"
    assert "LOCAL_RANK" not in os.environ

    with dpa._deepmd_device("cpu"):
        assert os.environ["DEVICE"] == "cpu"
        assert "LOCAL_RANK" not in os.environ


@pytest.mark.parametrize(("device", "warns"), [("cpu", False), ("cuda", True), ("cuda:1", True)])
def test_warns_when_deepmd_uses_another_device(monkeypatch, caplog, device, warns):
    env = types.SimpleNamespace(DEVICE=types.SimpleNamespace(type="cpu", index=None))
    monkeypatch.setitem(sys.modules, "deepmd.pt.utils.env", env)
    dpa._warn_if_other_device(device)
    assert bool(caplog.records) is warns


def test_separate_images_only_changes_mixed_boundaries():
    atoms = bulk("NiAl", "cesiumchloride", a=2.88)
    assert dpa.separate_images(atoms, 7.0) is atoms
    atoms.pbc = False
    assert dpa.separate_images(atoms, 7.0) is atoms


@pytest.mark.parametrize("cell", [[10, 10, 3], [[10, 0, 0], [4, 10, 0], [0, 0, 3]], [50, 50, 3], [0, 0, 3]])
def test_separate_images_leaves_the_gap(cell):
    # The third atom lies outside the smaller cells.
    atoms = Atoms("W3", positions=[[0, 0, 0], [9, 9, 1], [12, -1, 2]], cell=cell, pbc=[False, False, True])
    separated = dpa.separate_images(atoms, 7.0)

    np.testing.assert_allclose(separated.positions, atoms.positions)
    np.testing.assert_allclose(separated.cell[2], atoms.cell[2])
    for i in range(-2, 3):
        for j in range(-2, 3):
            if (i, j) == (0, 0):
                continue
            shift = i * separated.cell[0] + j * separated.cell[1]
            distances = np.linalg.norm((atoms.positions[:, None] - atoms.positions - shift)[..., :2], axis=-1)
            assert distances.min() >= 7.0 - 1e-9


@pytest.fixture(
    scope="module",
    params=[
        ("DPA4-Nano-OMat24-v20260805", "DPA4-Nano-OMat24-v20260805.pt"),
        ("DPA-4.1C-Air-OAM", "dpa-4.1c-air-oam-inference.pt"),
    ],
    ids=lambda param: param[0],
)
def calculator(request):
    """Small DPA4 models; skipped unless DeePMD-kit and the downloaded model are present."""
    pytest.importorskip("deepmd")
    name, filename = request.param
    if not (dpa.model_cache_dir("dpa") / filename).is_file():
        pytest.skip(f"{name} is not in the model cache")
    return atomdefectkit.load_model("dpa", {"model_name": name}, device="cpu")


def test_dpa_per_atom_energies_sum_to_total(calculator):
    atoms = bulk("NiAl", "cesiumchloride", a=2.88) * (2, 2, 2)
    atoms.rattle(0.05, seed=0)
    atoms.calc = calculator

    energies = atoms.get_potential_energies()
    assert energies.shape == (len(atoms),)
    assert energies.sum() == pytest.approx(atoms.get_potential_energy(), abs=1e-6)

    atoms.positions[0] += 0.05
    atoms.get_forces()
    assert "energies" not in calculator.results  # no values left from the previous positions
    assert atoms.get_potential_energies().sum() == pytest.approx(atoms.get_potential_energy(), abs=1e-6)


def test_dpa_forces_and_stress_match_finite_differences(calculator):
    atoms = bulk("NiAl", "cesiumchloride", a=2.9) * (2, 2, 2)
    atoms.rattle(0.05, seed=0)
    atoms.calc = calculator
    force, stress = atoms.get_forces()[0, 0], atoms.get_stress()[0]
    step = 0.01

    def energy(displacement=0.0, strain=0.0):
        moved = atoms.copy()
        moved.positions[0, 0] += displacement
        moved.set_cell(moved.cell.array @ np.diag([1 + strain, 1, 1]), scale_atoms=True)
        moved.calc = calculator
        return moved.get_potential_energy()

    assert -(energy(step) - energy(-step)) / (2 * step) == pytest.approx(force, abs=5e-3)
    numerical = (energy(strain=step) - energy(strain=-step)) / (2 * step * atoms.get_volume())
    assert numerical == pytest.approx(stress, abs=2e-3)


def test_dpa_does_not_couple_non_periodic_images(calculator):
    wire = bulk("NiAl", "cesiumchloride", a=2.88) * (3, 3, 2)
    wire.pbc = [False, False, True]
    padded = wire.copy()
    padded.set_cell([40, 40, wire.cell[2, 2]])
    wire.calc = padded.calc = calculator

    assert wire.get_potential_energy() == pytest.approx(padded.get_potential_energy(), abs=1e-4)
    # Stress times volume does not depend on the vacuum.
    np.testing.assert_allclose(
        wire.get_stress() * wire.get_volume(), padded.get_stress() * padded.get_volume(), atol=1e-3
    )
