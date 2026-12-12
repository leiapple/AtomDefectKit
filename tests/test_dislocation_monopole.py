import numpy as np
import pytest
from ase.calculators.emt import EMT

from atomdefectkit.dislocation import DislocationMonopole, b2_monopole_cell
from atomdefectkit.materials import B2, B2_DISLOCATIONS, DislocationGeometry

A0 = 2.88
# Order-of-magnitude NiAl constants (GPa); the builder only needs a stable cubic set.
CIJ = np.zeros((6, 6))
CIJ[:3, :3] = 135.0
np.fill_diagonal(CIJ[:3, :3], 200.0)
CIJ[3, 3] = CIJ[4, 4] = CIJ[5, 5] = 115.0


def _workflow(name, tmp_path, calculator=None):
    return DislocationMonopole("NiAl", A0, CIJ, calculator, name, working_dir=tmp_path)


def test_b2_has_the_four_paper_dislocations():
    assert B2.dislocations is not None
    characters = {name: geometry.character for name, geometry in B2.dislocations.items()}
    assert characters == {
        "edge_001_110": "edge",
        "screw_001_110": "screw",
        "edge_-111_110": "edge",
        "screw_-111_110": "screw",
    }
    for geometry in B2_DISLOCATIONS.values():
        assert np.dot(geometry.burgers, geometry.slip_plane) == 0
        assert np.dot(geometry.line_direction, geometry.slip_plane) == 0
    assert not B2_DISLOCATIONS["edge_001_110"].can_dissociate
    assert B2_DISLOCATIONS["screw_-111_110"].partial_burgers == (-0.5, 0.5, 0.5)


def test_geometry_validation():
    with pytest.raises(ValueError, match="Burgers vector must lie in the slip plane"):
        DislocationGeometry(burgers=(1, 1, 1), line_direction=(-1, 1, 0), slip_plane=(1, 1, 0))
    with pytest.raises(ValueError, match="half of burgers"):
        DislocationGeometry(
            burgers=(-1, 1, 1), line_direction=(-1, 1, 1), slip_plane=(1, 1, 0), partial_burgers=(0, 0, 1)
        )


def test_b2_monopole_cell_matches_reference():
    cell = b2_monopole_cell("NiAl", "screw_-111_110")
    assert cell == pytest.approx({"line_length": 20.0, "radius": 280.0, "boundary_width": 20.0})
    with pytest.raises(KeyError):
        b2_monopole_cell("W", "screw_-111_110")


def test_unknown_geometry_name(tmp_path):
    with pytest.raises(KeyError, match="no dislocation 'mixed'"):
        _workflow("mixed", tmp_path)


@pytest.mark.parametrize("name", list(B2_DISLOCATIONS))
def test_build_monopole_keeps_stoichiometry_and_fixes_shell(name, tmp_path):
    workflow = _workflow(name, tmp_path)
    atoms = workflow.build(radius=12.0, line_length=6.0, boundary_width=6.0)

    symbols, counts = np.unique(atoms.get_chemical_symbols(), return_counts=True)
    assert set(symbols) == {"Ni", "Al"}
    assert counts[0] == counts[1]
    assert list(atoms.pbc) == [False, False, True]
    assert 0 < atoms.info["n_fixed"] < len(atoms)
    assert atoms.info["character"] == B2_DISLOCATIONS[name].character
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 0.6 * A0 * np.sqrt(3.0) / 2.0


def test_dissociated_partials_sit_on_equivalent_sites(tmp_path):
    workflow = _workflow("screw_-111_110", tmp_path)
    atoms = workflow.build(radius=15.0, line_length=5.0, boundary_width=6.0, partial_separation=7.0)
    cores = np.array(atoms.info["core_positions_A"])
    step = B2_DISLOCATIONS["screw_-111_110"].glide_distance(A0)
    separation = cores[1, 0] - cores[0, 0]
    assert separation == pytest.approx(round(7.0 / step) * step)
    assert cores[0, 1] == pytest.approx(cores[1, 1])


def test_compact_dislocation_cannot_split(tmp_path):
    workflow = _workflow("edge_001_110", tmp_path)
    with pytest.raises(ValueError, match="no partial Burgers vector"):
        workflow.build(radius=10.0, partial_separation=5.0)


def test_relax_keeps_shell_fixed_and_lowers_energy(tmp_path):
    workflow = _workflow("screw_001_110", tmp_path, calculator=EMT())
    built = workflow.build(radius=10.0, line_length=3.0, boundary_width=6.0)
    fixed = built.constraints[0].index
    probe = built.copy()
    probe.calc = EMT()
    start = probe.get_potential_energy()

    relaxed = workflow.relax(fmax=0.5, max_steps=20)

    assert relaxed.get_potential_energy() < start
    np.testing.assert_allclose(relaxed.positions[fixed], built.positions[fixed])
    profile = workflow.energy_profile([5.0, 8.0])
    assert profile["excess_energy_per_length"].shape == (2,)
    assert profile["pre_log_factor"] > 0.0


def test_dd_map_is_saved(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    workflow = _workflow("edge_-111_110", tmp_path)
    workflow.build(radius=12.0, line_length=7.0, boundary_width=6.0, partial_separation=8.0)
    workflow.plot_differential_displacement_map(filename="dd.png", window=10.0)
    assert (tmp_path / "dislocation" / "edge_-111_110" / "dd.png").exists()
