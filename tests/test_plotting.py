"""Every plotting function writes its figure, for one dataset and for an overlay."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

from atomdefectkit import plotting
from atomdefectkit.data import reference_file
from atomdefectkit.results import PeierlsBarrierResult, PhononResult, StackingFaultCurve


def test_basic_properties_single_and_overlay(tmp_path):
    reference = reference_file("W", "basic_properties")
    single = plotting.plot_basic_properties(reference, tmp_path / "single.png")
    overlay = plotting.plot_basic_properties({"DFT": reference, "Model": reference}, tmp_path / "overlay.png")
    assert (tmp_path / "single.png").is_file() and single.endswith("single.png") and overlay.endswith("overlay.png")


def test_curve_plots(tmp_path):
    x = np.linspace(0.0, 1.0, 5)
    curve = StackingFaultCurve.from_arrays(x, np.sin(np.pi * x), label="A")
    barrier = PeierlsBarrierResult(x, 10 * np.sin(np.pi * x), label="A")
    paths = [
        plotting.plot_stacking_fault({"A": curve, "B": curve}, tmp_path / "sf.png"),
        plotting.plot_traction_separation((x, x), tmp_path / "ts.png"),
        plotting.plot_peierls_barrier(barrier, tmp_path / "neb.png"),
    ]
    assert all(path.endswith(".png") for path in paths)
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_phonon_and_core_trajectory_plots(tmp_path):
    result = PhononResult(
        distances=[np.linspace(0, 1, 4), np.linspace(1, 2, 4)],
        frequencies=[np.ones((4, 3)), np.ones((4, 3))],
        band_path=[["G", "X", "W"]],
        formula="Cu",
    )
    plotting.plot_phonon_dispersion(result, tmp_path / "phonon.png")
    profile = pd.DataFrame({"x_A": [0.0, 0.5, 1.0], "y_A": [0.0, -0.1, 0.0]})
    profile.attrs["angle_deg"] = 5.0
    plotting.plot_core_trajectory(profile, tmp_path / "core.png")
    assert (tmp_path / "phonon.png").is_file() and (tmp_path / "core.png").is_file()


def test_coverage_scan_plot(tmp_path):
    x = np.linspace(0.0, 3.0, 4)
    results = {
        "adsorbate": "O",
        "coverages": [0, 2],
        "ts_data": {0: {"x": x}, 2: {"x": x}},
        "mean_ts": {0: x, 2: 0.5 * x},
        "std_ts": {0: 0 * x, 2: 0.1 * x},
        "theta_eff": {0: 0.0, 2: 0.5},
        "gamma_data": {0: 2.0, 2: 1.5},
        "sigma_max": {0: 3.0, 2: 1.5},
    }
    paths = plotting.plot_coverage_scan(results, tmp_path)
    assert set(paths) == {"curves", "surface_energy", "sigma_max"}
    assert all((tmp_path / name).is_file() for name in (
        "ts_curves_colorbar_effcov.png", "surface_energy_bar_theta.png", "theta_vs_sigma_max.png"))


def test_atomman_cmap_shim_is_removed_after_use(monkeypatch):
    monkeypatch.delattr(matplotlib.cm, "get_cmap", raising=False)
    with plotting.atomman_cmap_compat():
        assert matplotlib.cm.get_cmap("viridis", 4).N == 4
    assert not hasattr(matplotlib.cm, "get_cmap")


@pytest.mark.parametrize(
    "key, label", [("vacancy_formation_energy", "Vacancy"), ("crowdion_formation_energy", "Crowdion")]
)
def test_point_defect_label(key, label):
    assert plotting.point_defect_label(key) == label
