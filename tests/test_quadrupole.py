from pathlib import Path

import numpy as np
import pytest

from atomdefectkit.b2 import B2Crystal, B2Workflow
from atomdefectkit.materials.b2 import build_b2
from atomdefectkit.quadrupole import (
    B2_QUADRUPOLE_GEOMETRIES,
    build_quadrupole_cell,
    glide_period,
    locate_cores,
    translated_endpoint,
)
from atomdefectkit.utils.eam import load_eam

POTENTIAL = Path(__file__).parent / "data" / "NiAl_Mishin2009.eam.alloy"
A0 = 2.8318
CIJ = np.zeros((6, 6))
CIJ[:3, :3] = 143.96
np.fill_diagonal(CIJ[:3, :3], 198.11)
CIJ[3, 3] = CIJ[4, 4] = CIJ[5, 5] = 121.96


@pytest.mark.parametrize(
    ("name", "period"),
    [
        ("edge_001_110", 1.0),
        ("screw_001_110", np.sqrt(2.0)),
        ("edge_-111_110", 1.0 / np.sqrt(3.0)),
        ("screw_-111_110", np.sqrt(6.0) / 3.0),
    ],
)
def test_b2_peierls_period_is_shortest_lattice_translation(name, period):
    assert glide_period(B2_QUADRUPOLE_GEOMETRIES[name]) == pytest.approx(period)


@pytest.mark.parametrize("name", sorted(B2_QUADRUPOLE_GEOMETRIES))
def test_quadrupole_bulk_is_perfect_b2_and_cells_match(name):
    quadrupole = build_quadrupole_cell(build_b2(("Ni", "Al"), A0), B2_QUADRUPOLE_GEOMETRIES[name], CIJ, n_glide=4)
    bulk = quadrupole.bulk
    assert len(bulk) % 2 == 0
    assert bulk.get_chemical_symbols().count("Ni") == len(bulk) // 2
    initial = quadrupole.configuration(0.0)
    final = translated_endpoint(initial, quadrupole.glide_translation())
    assert np.allclose(initial.cell.array, final.cell.array)
    assert initial.get_chemical_symbols() == final.get_chemical_symbols()
    assert initial.info["image_sum_spread_A"] < 0.05


def test_geometry_character():
    assert B2_QUADRUPOLE_GEOMETRIES["screw_001_110"].character == "screw"
    assert B2_QUADRUPOLE_GEOMETRIES["edge_-111_110"].character == "edge"


@pytest.mark.eam
def test_edge_001_quadrupole_neb_gives_symmetric_barrier(tmp_path):
    calc = load_eam(POTENTIAL, kind="eam/alloy", stride=10)
    workflow = B2Workflow(B2Crystal(("Ni", "Al"), A0), calculator=calc, working_dir=tmp_path)
    result = workflow.calculate_peierls_barrier(
        "edge_001_110", CIJ, n_glide=6, n_images=5, neb_fmax=2e-2, max_steps=500
    )

    assert result["peierls_period_A"] == pytest.approx(A0)
    assert result["burgers_A"] == pytest.approx(A0)
    assert abs(result["endpoint_energy_difference_eV"]) < 1e-3
    assert result["layout"] == "quadrupolar"
    assert 0.0 < result["E_P_peak_to_valley_eV_per_A"] < 0.05
    assert result["E_P_amplitude_eV_per_A"] == pytest.approx(0.5 * result["E_P_peak_to_valley_eV_per_A"])
    assert (tmp_path / "peierls_barrier" / "edge_001_110" / "barrier_profile.csv").is_file()


@pytest.mark.parametrize("name", sorted(B2_QUADRUPOLE_GEOMETRIES))
def test_quadrupolar_layout_puts_cores_on_different_planes(name):
    quadrupole = build_quadrupole_cell(build_b2(("Ni", "Al"), A0), B2_QUADRUPOLE_GEOMETRIES[name], CIJ, n_glide=4)
    cell = quadrupole.cell_vectors
    assert quadrupole.layout == "quadrupolar"
    # d = (U1 + U2) / 2, or -d (the same dislocations, cut the other way).
    assert np.allclose(np.abs(quadrupole.dipole[:2]), np.abs(0.5 * (cell[0, :2] + cell[1, :2])))
    atoms = quadrupole.configuration(0.0)
    removed = atoms.info["removed_atoms"]
    # Nearly stoichiometric; small a<111> cells can be off by a few atoms.
    assert abs(removed.count("Ni") - removed.count("Al")) <= max(1, 0.15 * len(removed))
    if quadrupole.geometry.character == "screw":
        assert removed == []


def test_translated_endpoint_moves_cores_by_one_period():
    quadrupole = build_quadrupole_cell(
        build_b2(("Ni", "Al"), A0), B2_QUADRUPOLE_GEOMETRIES["screw_001_110"], CIJ, n_glide=4
    )
    initial = quadrupole.configuration(0.0)
    final = translated_endpoint(initial, quadrupole.glide_translation())
    assert final.get_chemical_symbols() == initial.get_chemical_symbols()
    assert np.allclose(final.cell.array, initial.cell.array)
    # Atoms move by a fraction of b, most of them much less.
    shifts = np.linalg.norm(final.positions - initial.positions, axis=1)
    assert np.median(shifts) < 0.5
    assert shifts.max() < A0
    start = [core["x_A"] for core in locate_cores(initial, quadrupole)]
    end = [core["x_A"] for core in locate_cores(final, quadrupole)]
    assert np.allclose(np.subtract(end, start), quadrupole.glide_distance, atol=1.5)


def test_split_screw_quadrupole_has_exact_plastic_shift():
    quadrupole = build_quadrupole_cell(
        build_b2(("Ni", "Al"), A0), B2_QUADRUPOLE_GEOMETRIES["screw_-111_110"], CIJ, n_glide=6,
        partial_separation=7.0,
    )
    assert quadrupole.partial_separation > 0.0
    burgers = np.sqrt(3.0) * A0
    assert np.allclose(np.abs(quadrupole.plastic_shift()[:, 2]), 0.5 * burgers)
    atoms = quadrupole.configuration(0.0)
    assert atoms.info["removed_atoms"] == []
