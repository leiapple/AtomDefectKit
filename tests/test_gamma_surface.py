from pathlib import Path

import numpy as np
import pytest

from atomdefectkit import plotting
from atomdefectkit.b2 import B2Crystal, B2Workflow, cubic_elastic_summary
from atomdefectkit.gamma_surface import GammaSurfaceWorkflow, count_layers, mirror_symmetry, oriented_cell
from atomdefectkit.materials import B2_GAMMA_SURFACE_PLANE, B2_GAMMA_SURFACE_VECTORS
from atomdefectkit.materials.b2 import build_b2
from atomdefectkit.results import GammaSurface
from atomdefectkit.utils.eam import load_eam

POTENTIAL = Path(__file__).parent / "data" / "NiAl_Mishin2009.eam.alloy"
A0 = 2.8318  # EAM09 lattice constant (A)


@pytest.fixture(scope="module")
def nial_eam():
    return load_eam(POTENTIAL, kind="eam/alloy", stride=10)


def test_oriented_110_cell_is_periodic_with_requested_layers():
    cell = oriented_cell(build_b2(("Ni", "Al"), A0), (0, 0, 1), (1, -1, 0), (1, 1, 0), n_layers=40)

    assert count_layers(cell) == 40
    assert len(cell) == 80
    assert cell.get_chemical_formula() == "Al40Ni40"
    assert np.allclose(cell.cell.lengths(), [A0, A0 * np.sqrt(2), 40 * A0 / np.sqrt(2)])
    assert np.allclose(cell.cell.angles(), 90.0)


def test_oriented_cell_rejects_out_of_plane_vector():
    with pytest.raises(ValueError, match="slip plane"):
        oriented_cell(build_b2(("Ni", "Al"), A0), (1, 0, 0), (1, -1, 0), (1, 1, 0))


def test_mirror_symmetry_folds_grid():
    mapping = mirror_symmetry(8, 6)
    assert mapping(7, 5) == (1, 1)
    assert mapping(3, 2) == (3, 2)


def _surface():
    u = np.linspace(0, 1, 5)
    v = np.linspace(0, 1, 5)
    energies = np.sin(np.pi * u)[:, None] ** 2 + np.sin(np.pi * v)[None, :] ** 2
    return GammaSurface(u, v, energies, vectors=[[2.0, 0, 0], [0, 3.0, 0]], plane=(1, 1, 0),
                        directions=((0, 0, 1), (1, -1, 0)), label="test")


def test_gamma_surface_csv_round_trip_and_line_cut(tmp_path):
    surface = _surface()
    surface.to_csv(tmp_path / "gs.csv")
    loaded = GammaSurface.from_csv(tmp_path / "gs.csv", vectors=surface.vectors)

    assert np.allclose(loaded.energies, surface.energies)
    assert surface.energy_at(0.5, 0.5) == pytest.approx(2.0)
    assert surface.energy_at(1.5, 0.0) == pytest.approx(1.0)
    line = surface.line((0, 0), (0.5, 0.5), n_points=3)
    assert np.allclose(line.energies, [0.0, 1.0, 2.0])
    assert surface.to_dict()["plane"] == [1, 1, 0]


def test_plot_gamma_surface(tmp_path):
    path = plotting.plot_gamma_surface(_surface(), tmp_path / "gs.png", marks={"APB": (0.5, 0.5)})
    assert Path(path).is_file()


def test_cubic_elastic_summary_zener_ratio():
    cij = np.zeros((6, 6))
    cij[:3, :3] = 100.0
    np.fill_diagonal(cij[:3, :3], 200.0)
    cij[3, 3] = 50.0
    assert cubic_elastic_summary(cij)["zener_ratio"] == pytest.approx(1.0)


@pytest.mark.eam
def test_nial_apb_energy_matches_la_rosa_2025(nial_eam, tmp_path):
    workflow = B2Workflow(B2Crystal(("Ni", "Al"), A0), calculator=nial_eam, working_dir=tmp_path)
    # Paper (EAM09, tilt cell, 40 layers): 690 mJ/m^2.
    assert workflow.calculate_apb_energy(n_layers=20) == pytest.approx(0.690, abs=0.015)


@pytest.mark.eam
def test_tilt_fault_is_periodic_and_symmetric(nial_eam, tmp_path):
    workflow = GammaSurfaceWorkflow(
        build_b2(("Ni", "Al"), A0), nial_eam, B2_GAMMA_SURFACE_PLANE, *B2_GAMMA_SURFACE_VECTORS,
        n_layers=12, working_dir=tmp_path,
    )
    assert workflow.fault_energy(1.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert workflow.fault_energy(0.25, 0.0) == pytest.approx(workflow.fault_energy(0.75, 0.0), abs=1e-6)

    folded = workflow.calculate_surface(4, 4, symmetry=mirror_symmetry(4, 4))
    full = workflow.calculate_surface(4, 4)
    assert np.allclose(folded.energies, full.energies, atol=1e-6)
    # The 1/2<111> APB is a local minimum along the [1-11] path (paper, Fig. 2c).
    assert full.energies[2, 2] < full.energies[1, 1]


@pytest.mark.eam
def test_b2_gamma_surface_and_paths_write_outputs(nial_eam, tmp_path):
    workflow = B2Workflow(B2Crystal(("Ni", "Al"), A0), calculator=nial_eam, working_dir=tmp_path)
    surface = workflow.calculate_gamma_surface(n_u=2, n_v=2, n_layers=8)
    paths = workflow.calculate_gamma_paths(n_points=2, n_layers=8)

    assert surface.energies.shape == (3, 3)
    assert set(paths) == {"[001]", "[1-10]", "[1-11]"}
    assert paths["[1-11]"][1] == pytest.approx(surface.energies[1, 1])
    assert (tmp_path / "gamma_surface" / "b2_gamma_surface.csv").is_file()
    assert (tmp_path / "gamma_surface" / "b2_gamma_surface.png").is_file()
    assert (tmp_path / "gamma_lines" / "b2_gamma_lines.csv").is_file()
