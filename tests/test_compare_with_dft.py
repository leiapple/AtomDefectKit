import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from atomdefectkit.data import reference_file
from atomdefectkit.results import PeierlsBarrierResult

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_with_dft.py"


@pytest.fixture(scope="module")
def compare_script():
    spec = importlib.util.spec_from_file_location("compare_with_dft", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_run(path, material="W", label="Model"):
    """A benchmark output directory whose model results equal the packaged DFT data."""
    path.mkdir()
    (path / "results.json").write_text(json.dumps({"material": material, "label": label}))
    shutil.copy(reference_file(material, "basic_properties"), path / "basic_properties.json")
    data = np.loadtxt(reference_file(material, "stacking_fault", "110"), delimiter=",")
    np.savetxt(path / "stacking_fault_110.csv", data, delimiter=",",
               header="reaction_coordinate,energy_J_per_m2", comments="")
    shutil.copy(reference_file(material, "traction_separation", "100"), path / "traction_separation_100.csv")
    return path


def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_compare_writes_overlays_and_zero_differences_for_identical_data(tmp_path, compare_script):
    run = fake_run(tmp_path / "run")
    reference = compare_script.read_barrier(reference_file("W", "peierls_barrier"), label="Model")
    reference.to_csv(run / "peierls_barrier.csv")

    written = compare_script.compare(run)

    assert set(written) == {
        "basic_properties", "stacking_fault_110", "traction_separation_100", "peierls_barrier", "differences",
    }
    for path in written.values():
        assert Path(path).is_file() and Path(path).parent == run / "comparison"
    rows = read_rows(written["differences"])
    kinds = {row["kind"] for row in rows}
    assert kinds == {"basic", "stacking_fault", "traction_separation", "peierls_barrier"}
    assert all(float(row["difference"]) == pytest.approx(0.0, abs=1e-9) for row in rows)
    assert {row["model_label"] for row in rows} == {"Model"}


def test_packaged_barrier_is_converted_to_mev_per_dislocation(compare_script):
    raw = np.loadtxt(reference_file("W", "peierls_barrier"))
    barrier = compare_script.read_barrier(reference_file("W", "peierls_barrier"))

    assert isinstance(barrier, PeierlsBarrierResult)
    assert barrier.reaction_coordinate[-1] == pytest.approx(1.0)
    assert barrier.barrier_mev == pytest.approx(1000 * (raw[:, 2].max() - raw[:, 2].min()) / 2)


def test_custom_reference_dir_and_two_runs(tmp_path, compare_script):
    run_a = fake_run(tmp_path / "a", label="A")
    run_b = fake_run(tmp_path / "b", label="B")
    reference_dir = tmp_path / "my_dft"
    reference_dir.mkdir()
    data = json.loads(reference_file("W", "basic_properties").read_text())
    data["C11"] += 10.0
    (reference_dir / "basic_properties.json").write_text(json.dumps(data))

    written = compare_script.compare([run_a, run_b], reference_dir=reference_dir, reference_label="PBE",
                                     output_dir=tmp_path / "out")

    rows = read_rows(written["differences"])
    c11 = [row for row in rows if row["property"] == "C11"]
    assert [row["model_label"] for row in c11] == ["A", "B"]
    assert all(float(row["difference"]) == pytest.approx(-10.0) for row in c11)
    # Curves without reference files are still plotted, model-only.
    assert Path(written["stacking_fault_110"]).is_file()
    assert {row["kind"] for row in rows} == {"basic"}


def test_cli_requires_a_material(tmp_path, compare_script):
    (tmp_path / "run").mkdir()
    with pytest.raises(SystemExit, match="--material"):
        compare_script.main([str(tmp_path / "run")])
