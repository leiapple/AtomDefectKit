import json

import pytest
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties, register_step
from atomdefectkit.benchmarks import ALL_STEPS, run_benchmark, safe_label
from atomdefectkit.steps import STEP_REGISTRY, get_step, resolve_steps, step_options


@pytest.fixture
def clean_steps():
    saved = dict(STEP_REGISTRY)
    yield
    STEP_REGISTRY.clear()
    STEP_REGISTRY.update(saved)


def test_built_in_steps_are_registered_in_run_order():
    assert tuple(STEP_REGISTRY)[: len(ALL_STEPS)] == ALL_STEPS
    for name in ALL_STEPS[1:]:
        assert get_step(name).requires == ("basic",)


def test_resolve_steps_adds_requirements_and_keeps_registration_order():
    assert resolve_steps(["screw", "phonon"]) == ["basic", "phonon", "screw"]
    assert resolve_steps(["basic"]) == ["basic"]
    with pytest.raises(ValueError, match="Unknown benchmark step 'nope'"):
        resolve_steps(["nope"])


def test_step_options_merge_defaults_and_reject_typos():
    options = step_options(["basic", "stacking_fault"], {"stacking_fault": {"fmax": 0.01}})

    assert options["stacking_fault"]["fmax"] == 0.01
    assert options["stacking_fault"]["max_steps"] == 1000
    assert options["basic"] == dict(get_step("basic").options)
    with pytest.raises(ValueError, match="Unknown option\\(s\\) for step 'stacking_fault': fmx"):
        step_options(["stacking_fault"], {"stacking_fault": {"fmx": 0.01}})


def test_dependency_cycles_are_reported(clean_steps):
    register_step("a", requires=("b",))(lambda ctx: None)
    register_step("b", requires=("a",))(lambda ctx: None)

    with pytest.raises(ValueError, match="cycle"):
        resolve_steps(["a"])


def test_duplicate_registration_needs_overwrite(clean_steps):
    register_step("custom")(lambda ctx: None)
    with pytest.raises(ValueError, match="already registered"):
        register_step("custom")(lambda ctx: None)
    register_step("custom", overwrite=True)(lambda ctx: None)


def test_custom_step_runs_after_its_requirements_and_is_saved(tmp_path, clean_steps):
    seen = {}

    @register_step("volume_per_atom", requires=("basic",), options={"scale": 1.0})
    def volume_per_atom(ctx):
        """Volume per atom of the equilibrium cell."""
        atoms = ctx.results["basic"]["atoms"]
        seen["options"] = ctx.options
        return {"value": ctx.options["scale"] * atoms.get_volume() / len(atoms), "atoms": atoms}

    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    results = run_benchmark(
        workflow, "Cu", initial_a0=2.87, steps=["volume_per_atom"], plot=False,
        step_options={"volume_per_atom": {"scale": 2.0}, "basic": {"eos_scales": (0.98, 1.02, 5)}},
    )

    summary = json.loads((tmp_path / "results.json").read_text())
    assert summary["steps"] == ["basic", "volume_per_atom"]
    assert seen["options"] == {"scale": 2.0}
    assert summary["results"]["volume_per_atom"] == {"value": pytest.approx(results["volume_per_atom"]["value"])}
    assert get_step("volume_per_atom").description == "Volume per atom of the equilibrium cell."


def test_unknown_options_fail_before_any_calculation(tmp_path):
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)

    with pytest.raises(ValueError, match="Unknown option"):
        run_benchmark(workflow, "Nb", step_options={"screw": {"n_imgs": 3}})
    assert not (tmp_path / "results.json").exists()


def test_legacy_keywords_map_to_step_options(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr("atomdefectkit.benchmarks.resolve_steps", lambda steps: [])
    monkeypatch.setattr(
        "atomdefectkit.benchmarks.merge_step_options",
        lambda order, overrides: captured.update(overrides) or {},
    )
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)

    run_benchmark(workflow, "Nb", sf_num_steps={"110": 50}, ts_cell_optimizer="SciPyFminCG")

    assert captured == {
        "stacking_fault": {"num_steps": {"110": 50}},
        "traction_separation": {"cell_optimizer": "SciPyFminCG"},
    }


@pytest.mark.parametrize(
    ("label", "expected"), [("110", "110"), ("{011}<100>", "011_100"), ("{1-10}<111>", "1-10_111")]
)
def test_safe_label(label, expected):
    assert safe_label(label) == expected
