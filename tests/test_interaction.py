"""Tests for solute--screw-dislocation interaction energies.

The W EAM potential (``tests/data/w_eam4.fs``) only describes W. For solutes,
a second species is made by scaling the W embedding and repulsion; it is not
a physical alloy, but it exercises the full energy cycle quickly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.build import bulk
from ase.geometry import find_mic
from matscipy.calculators.eam import EAM
from matscipy.calculators.eam.calculator import _make_splines
from matscipy.calculators.eam.io import read_eam

from atomdefectkit.interaction import (
    CORE_SITES,
    EnergyCycle,
    SoluteDislocationInteraction,
    bcc_interstitial_sites,
)

POTENTIAL = Path(__file__).parent / "data" / "w_eam4.fs"
A0_W = 3.1862660995724843


def w_with_fake_solute(solute_number, stride=50, scale=1.15):
    """W EAM plus a second species with scaled embedding and repulsion."""
    _, params, F, f, rep = read_eam(str(POTENTIAL), kind="eam/fs")
    F, f, rep = F[..., ::stride], f[..., ::stride], rep[..., ::stride]
    embedding = np.stack([F[0], scale * F[0]])
    density = np.broadcast_to(f[0, 0], (2, 2, f.shape[-1])).copy()
    pair = np.broadcast_to(rep[0, 0], (2, 2, rep.shape[-1])).copy()
    pair[1, 1] *= scale
    pair[0, 1] = pair[1, 0] = 0.5 * (1.0 + scale) * rep[0, 0]
    dr = params.distance_grid_spacing * stride
    return EAM(
        atomic_numbers=[74, solute_number],
        F=_make_splines(params.density_grid_spacing * stride, embedding),
        f=_make_splines(dr, density),
        rep=_make_splines(dr, pair),
        cutoff=params.cutoff,
    )


def w_cubic_constants():
    cij = np.zeros((6, 6))
    cij[:3, :3] = 205.0
    np.fill_diagonal(cij[:3, :3], 533.0)
    cij[3, 3] = cij[4, 4] = cij[5, 5] = 163.0
    return cij


def make_workflow(tmp_path, solute_number=73, a0=A0_W, **kwargs):
    return SoluteDislocationInteraction(
        "W",
        calculator=w_with_fake_solute(solute_number),
        lattice_constant=a0,
        elastic_constants=w_cubic_constants(),
        sizemults=(5, 4.5),
        fmax=0.05,
        steps=300,
        working_dir=tmp_path,
        **kwargs,
    )


def test_energy_cycle_is_per_solute():
    cycle = EnergyCycle(-100.0, -103.0, -50.0, -50.5, n_solutes=2)
    assert cycle.interaction_energy == pytest.approx((-3.0 + 0.5) / 2)
    with pytest.raises(ValueError):
        EnergyCycle(0, 0, 0, 0, n_solutes=0).interaction_energy


def test_bcc_interstitial_sites_have_bcc_coordination():
    cell = bulk("W", "bcc", a=3.0, cubic=True).repeat(2)
    sites = bcc_interstitial_sites(cell, 3.0)

    assert len(sites["octahedral"]) == 3 * len(cell)
    assert len(sites["tetrahedral"]) == 6 * len(cell)
    _, d_oct = find_mic(cell.positions - sites["octahedral"][0], cell.cell, True)
    _, d_tet = find_mic(cell.positions - sites["tetrahedral"][0], cell.cell, True)
    assert np.sort(d_oct)[:2] == pytest.approx([1.5, 1.5])
    assert np.sort(d_tet)[:4] == pytest.approx([3.0 * np.sqrt(5) / 4] * 4)


@pytest.fixture(scope="module")
def w_cell(tmp_path_factory):
    workflow = make_workflow(tmp_path_factory.mktemp("w"))
    return workflow, workflow.prepare(1)


def test_two_cores_of_opposite_sign_at_column_triangles(w_cell):
    workflow, cell = w_cell
    plus, minus = cell["cores"]

    assert (plus.sign, minus.sign) == (1, -1)
    columns = cell["base"].positions[list(plus.column_atoms), :2]
    sides = np.linalg.norm(columns - np.roll(columns, 1, axis=0), axis=1)
    assert sides == pytest.approx([A0_W * np.sqrt(2.0 / 3.0)] * 3, abs=1e-3)


@pytest.mark.parametrize(
    "site, reference_xy",
    [
        # W reduced coordinates (units of a0) used in calc_all_bcc_cno.py.
        ("P", [[6.120016153897630, 3.060008076948815], [12.243170777617772, 3.060008076948815]]),
        ("O5", [[6.951710656863206, 3.771185338729945], [13.077689903423607, 2.348830815167685]]),
    ],
)
def test_core_sites_reproduce_the_w_reference_coordinates(w_cell, site, reference_xy):
    workflow, cell = w_cell
    positions = [workflow._core_site_position(cell, core, CORE_SITES[site]) for core in cell["cores"]]
    expected = np.asarray(reference_xy) * A0_W
    assert np.asarray(positions)[:, :2] == pytest.approx(expected, abs=0.05)


def test_substitutional_sites_are_symmetry_reduced_shells(w_cell):
    workflow, _ = w_cell
    sites = workflow.substitutional_sites(4.0)

    first = sites.iloc[0]
    assert first.r_A == pytest.approx(A0_W * np.sqrt(2.0) / 3.0, abs=1e-3)
    assert first.multiplicity == 3
    assert (sites.multiplicity == 3).all()
    assert np.all(np.diff(sites.r_A) >= -1e-9)


def test_reference_atom_pair_is_the_first_shell_at_both_cores(tmp_path):
    workflow = make_workflow(tmp_path)
    sites = workflow.substitutional_sites(2.0, line_repeat=2)
    base = workflow.prepare(2)["base"]

    def same_column(i, j):
        return np.allclose(base.positions[i, :2], base.positions[j, :2], atol=1e-2)

    # Atoms 45 and 168 are the pair used in calculate_w_substitutional_10_models.py.
    assert same_column(sites.atom_id[0], 45)
    assert same_column(sites.partner_atom[0], 168)


def test_host_on_host_site_gives_zero(w_cell):
    workflow, _ = w_cell
    result = workflow.substitutional("W", [0])
    assert result["E_int_eV_per_solute"] == 0.0


def test_substitutional_map_saves_rows_and_resumes(tmp_path):
    workflow = make_workflow(tmp_path)
    frame = workflow.substitutional_map("Ta", r_cut=3.0)

    assert len(frame) == len(workflow.substitutional_sites(3.0))
    assert frame["converged"].all()
    assert np.isfinite(frame["E_int_eV_per_solute"]).all()
    saved = pd.read_csv(tmp_path / "interaction" / "W_Ta_substitutional_map.csv")
    assert len(saved) == len(frame)

    restarted = make_workflow(tmp_path)
    again = restarted.substitutional_map("Ta", r_cut=3.0)
    assert len(restarted.records) == len(frame)
    assert again["E_int_eV_per_solute"].to_numpy() == pytest.approx(frame["E_int_eV_per_solute"].to_numpy())


@pytest.mark.parametrize("reference", ["bulk_octahedral", "same_cell"])
def test_named_interstitial_site_at_both_cores(w_cell, reference):
    workflow, _ = w_cell
    result = workflow.interstitial("Ta", site="O5", n_per_core=2, reference=reference)

    assert result["n_solutes"] == 2
    assert result["reference"] == reference
    assert np.isfinite(result["E_int_eV_per_solute"])
    assert result["r_initial_A"] == pytest.approx(np.hypot(*CORE_SITES["O5"][:2]) * A0_W, abs=0.3)


def test_interstitial_reference_must_be_known(w_cell):
    workflow, _ = w_cell
    with pytest.raises(ValueError, match="reference must be one of"):
        workflow.interstitial("Ta", site="P", reference="vacuum")


def test_interstitial_sites_follow_the_dislocated_lattice(w_cell):
    workflow, cell = w_cell
    sites = workflow.interstitial_sites(3.0)

    assert set(sites["kind"]) == {"octahedral", "tetrahedral"}
    assert (sites["r_A"] <= 3.0).all()
    # The screw displacement is along the line, so z moves and x, y barely do.
    assert np.abs(sites["x_A"] - sites["x_base_A"]).max() < 0.2
    assert np.abs(sites["z_A"] - sites["z_base_A"]).max() > 0.3


def test_w_c_reference_and_plots(tmp_path):
    from atomdefectkit.interaction import (
        load_line_concentration_reference,
        plot_interaction_map,
        plot_line_length_scan,
    )

    reference = load_line_concentration_reference("W", "C")
    assert set(reference["source"]) >= {"DFT", "Line-tension model"}
    with pytest.raises(KeyError):
        load_line_concentration_reference("Mo", "C")

    scan = pd.DataFrame({"x_line": [1.0, 0.5], "E_int_eV_per_solute": [-1.9, -1.7]})
    plot_line_length_scan(scan, tmp_path / "scan.png", reference=reference)
    sites = pd.DataFrame({"dx_A": [0.0, -2.5], "dy_A": [-1.5, -1.5], "r_A": [1.5, 2.9],
                          "E_int_eV_per_solute": [-0.2, 0.05]})
    plot_interaction_map(sites, tmp_path / "map.png")
    assert (tmp_path / "scan.png").is_file() and (tmp_path / "map.png").is_file()
