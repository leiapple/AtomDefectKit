import numpy as np
import pytest
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties
from atomdefectkit.b2 import B2Crystal
from atomdefectkit.benchmarks import run_benchmark
from atomdefectkit.bulk import check_cubic_stability
from atomdefectkit.dislocation import DislocationMonopole
from atomdefectkit.materials import BCC
from atomdefectkit.screw import ScrewDislocation


def _cij(c11=300.0, c12=150.0, c44=100.0):
    cij = np.eye(6)
    cij[0, 0] = cij[1, 1] = cij[2, 2] = c11
    cij[0, 1] = cij[1, 0] = cij[0, 2] = cij[2, 0] = cij[1, 2] = cij[2, 1] = c12
    cij[3, 3] = cij[4, 4] = cij[5, 5] = c44
    return cij


def test_negative_c44_aborts_the_screw_dislocation(tmp_path):
    with pytest.raises(ValueError, match=r"C44 = -5 GPa is not positive.*Aborting"):
        ScrewDislocation("V", 3.0, _cij(c44=-5.0), calculator=None, working_dir=tmp_path)


def test_negative_c44_aborts_the_monopole(tmp_path):
    with pytest.raises(ValueError, match="C44 = -5 GPa is not positive"):
        DislocationMonopole("NiAl", 2.88, _cij(c44=-5.0), None, "screw_-111_110", working_dir=tmp_path)


def test_unstable_cubic_elastic_constants_name_every_violated_criterion():
    with pytest.raises(ValueError, match="mechanically unstable for cubic BCC") as info:
        check_cubic_stability(_cij(c11=100.0, c12=120.0, c44=10.0), "bcc")
    assert "C11 - C12 = -20 GPa" in str(info.value) and "C44" not in str(info.value).split(":")[-1]
    check_cubic_stability(_cij())


def test_benchmark_reports_negative_c44_and_skips_the_screw_step(tmp_path, monkeypatch):
    import dataclasses

    from atomdefectkit.steps import STEP_REGISTRY

    def fake_basic(ctx):
        return {"a0": 3.0, "cij": _cij(c44=-5.0), "atoms": None}

    monkeypatch.setitem(STEP_REGISTRY, "basic", dataclasses.replace(STEP_REGISTRY["basic"], function=fake_basic))
    results = run_benchmark(BasicProperties(calculator=EMT(), working_dir=tmp_path), "V", steps=["screw"], plot=False)

    assert "C44 = -5 GPa is not positive" in results["screw"]["skipped"]


def test_screw_workflow_needs_a_screw_geometry(tmp_path):
    material = B2Crystal(("Ni", "Al"), 2.88).to_material()
    with pytest.raises(ValueError, match="defines no screw-dislocation geometry"):
        ScrewDislocation(material, 2.88, np.eye(6), calculator=None, working_dir=tmp_path)

    tungsten = ScrewDislocation("W", 3.16, np.eye(6) * 100, calculator=None, working_dir=tmp_path)
    assert tungsten.material is not None and tungsten.geometry is BCC.screw
    assert np.allclose(tungsten.peierls_offset(), [3.16 * np.sqrt(6) / 3, 0, 0])
