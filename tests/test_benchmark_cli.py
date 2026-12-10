import importlib.util
import json
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

from atomdefectkit.materials import (
    B2,
    BCC,
    available_prototypes,
    get_material,
    get_prototype,
    resolve_material,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("run_benchmark_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prototypes_and_b2_compounds_are_registered():
    assert {"bcc", "b2"} <= set(available_prototypes())
    assert get_prototype("B2") is B2
    for compound, species in [("NiAl", ("Ni", "Al")), ("CoTi", ("Co", "Ti")), ("FeAl", ("Fe", "Al"))]:
        material = get_material(compound)
        assert material.prototype is B2 and material.species == species


def test_resolve_material_builds_unregistered_compounds_from_the_formula():
    cuzn = resolve_material("CuZn", 2.95, structure="b2")
    assert cuzn.prototype is B2 and cuzn.species == ("Cu", "Zn")
    assert resolve_material("ZnCu", 2.95, structure="b2").species == ("Zn", "Cu")
    assert resolve_material("Cr", 2.88).prototype is BCC
    assert resolve_material("NiAl", structure="b2", initial_a0=2.9).initial_a0 == 2.9


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (("NiAl",), {"structure": "bcc"}, "registered as b2, not bcc"),
        (("W",), {"structure": "b2"}, "registered as bcc, not b2"),
        (("CuZn",), {"structure": "b2"}, "pass initial_a0"),
        (("Ni3Al",), {"structure": "b2", "initial_a0": 3.0}, "one atom per species"),
        (("CuZn",), {"structure": "hcp", "initial_a0": 3.0}, "Unknown crystal structure 'hcp'"),
        (("CuZnAl",), {"structure": "b2", "initial_a0": 3.0}, "needs 2 species"),
    ],
)
def test_resolve_material_errors(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_material(*args, **kwargs)


def test_cli_runs_a_registered_b2_compound(cli, tmp_path, monkeypatch):
    monkeypatch.setattr("atomdefectkit.basic_properties.load_model", lambda *args, **kwargs: EMT())

    cli.main([
        "--model", "emt", "--element", "NiAl", "--initial-a0", "3.04", "--steps", "basic,stacking_fault",
        "--step-options",
        json.dumps({"basic": {"eos_scales": [0.98, 1.02, 5]},
                    "stacking_fault": {"default_n_points": 2, "n_layers": 8, "write_xyz": False}}),
        "--no-plots", "--working-dir", str(tmp_path),
    ])

    summary = json.loads((tmp_path / "results.json").read_text())
    assert summary["material"] == "NiAl" and summary["structure"] == "b2"
    assert set(summary["results"]["stacking_fault"]) == {"{011}<100>", "{1-10}<111>"}
    assert (tmp_path / "stacking_fault_011_100.csv").is_file()
    assert (tmp_path / "stacking_fault_1-10_111.csv").is_file()
    assert "(1, 1, 0)" in json.loads((tmp_path / "basic_properties.json").read_text())["surface_energies"]


def test_cli_rejects_a_structure_mismatch_before_loading_the_model(cli, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model loaded")

    monkeypatch.setattr("atomdefectkit.basic_properties.load_model", fail)
    with pytest.raises(SystemExit, match="registered as b2"):
        cli.main(["--model", "emt", "--element", "NiAl", "--structure", "bcc"])
    with pytest.raises(SystemExit):  # argparse: invalid choice
        cli.main(["--model", "emt", "--element", "X", "--structure", "hcp"])
