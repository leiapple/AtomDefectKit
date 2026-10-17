"""Tests for the screw-theory site energies (W EAM with a scaled fake solute)."""

import numpy as np
import pytest
from test_interaction import A0_W, w_cubic_constants, w_with_fake_solute

from atomdefectkit.solute_screw import SoluteScrewInteraction


def make_screw(tmp_path, **kwargs):
    settings = {"sizemults": (5, 4.5), "line_repeat": 1, "fmax": 0.02, "pre_optimizer": None, "steps": 300}
    settings.update(kwargs)
    return SoluteScrewInteraction("W", calculator=w_with_fake_solute(73), lattice_constant=A0_W,
                                  elastic_constants=w_cubic_constants(), working_dir=tmp_path, **settings)


def test_host_as_solute_gives_zero_site_energies(tmp_path):
    screw = make_screw(tmp_path)
    sites = screw.site_energies("W", shells=4, min_core2_ratio=None)
    delta_u = screw.delta_u_lattice(sites)

    assert np.abs(sites["E_int_eV_per_solute"]).max() < 1e-6
    assert screw.delta_u_collective(delta_u) == pytest.approx(0.0, abs=1e-6)


@pytest.fixture(scope="module")
def ta_map(tmp_path_factory):
    screw = make_screw(tmp_path_factory.mktemp("screw"))
    return screw, screw.site_energies("Ta", shells=3, min_core2_ratio=None)


def test_threefold_equivalent_columns_have_equal_energy(ta_map):
    screw, sites = ta_map
    first = sites.iloc[0]
    members = [int(m) for m in first.members.split(",")]
    energies = [screw.substitutional("Ta", [m], label=f"sym_{m}")["E_int_eV_per_solute"] for m in members]

    assert len(members) == 3
    assert np.ptp(energies) < 5e-3
    assert all(screw.results()["core_ok"].astype(str).str.lower() == "true")


def test_delta_u_by_lattice_mapping_matches_moving_the_core(ta_map):
    screw, sites = ta_map
    delta_u = screw.delta_u_lattice(sites)
    inside = delta_u[delta_u.inside_map].sort_values("r_A")

    check = screw.compare_delta_u("Ta", sites, inside.atom_id.iloc[:2])
    assert np.abs(check["difference_eV"]).max() < 0.01
    assert screw.delta_u_collective(delta_u) > 0.0


def test_shell_convergence_is_monotonic_in_the_map(ta_map):
    screw, sites = ta_map
    frame = screw.shell_convergence(sites)
    assert list(frame.shells) == sorted(sites.shell.unique())
    assert np.all(np.diff(frame.r_cut_A) > 0)


def test_random_alloy_route_gives_finite_spread_and_resumes(tmp_path):
    screw = make_screw(tmp_path)
    frame = screw.random_alloy_valley_energies({"W": 0.8, "Ta": 0.2}, n_configs=3, seed=11)
    summary = screw.delta_ep_from_random(frame)

    assert list(frame.seed) == [11, 12, 13]
    assert frame["dE_per_core_eV"].to_numpy() == pytest.approx(0.5 * frame["dE_eV"].to_numpy())
    assert summary["dE_p_eV"] > 0 and summary["dE_p_ci95_eV"][0] <= summary["dE_p_ci95_eV"][1]
    again = make_screw(tmp_path).random_alloy_valley_energies({"W": 0.8, "Ta": 0.2}, n_configs=3, seed=11)
    assert again["dE_eV"].to_numpy() == pytest.approx(frame["dE_eV"].to_numpy())


def test_binary_superposition_reproduces_baruffi_table_ii():
    from atomdefectkit.solute_screw import delta_ep_binary, host_dilute_from_matching

    du_w = host_dilute_from_matching(136.9, c_match=0.01)
    assert du_w == pytest.approx(194.0, abs=0.5)
    for c_ta, table in ((0.2, 60), (0.4, 79), (0.5, 84)):
        assert delta_ep_binary(c_ta, 136.9, 194.0) == pytest.approx(table, abs=0.6)
    assert delta_ep_binary(0.0, 136.9, 194.0) == 0.0
