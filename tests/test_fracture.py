"""Tests for anisotropic fracture criteria."""

import numpy as np
import pytest
from ase.constraints import FixAtoms

from atomdefectkit.fracture import FractureSimulation, RiceCriterionResult


@pytest.fixture
def matlab_reference_case():
    """Return the cubic material and crack system in rice_criterion_aniso.m."""
    return FractureSimulation.from_cubic(
        c11=243.0,
        c12=145.0,
        c44=116.0,
        crack_plane_normal=(1, 1, 2),
        crack_front=(1, -1, 0),
    )


def test_crack_coordinate_system_matches_matlab_reference(matlab_reference_case):
    expected = np.array(
        [
            [1, 1, -1],
            [1, 1, 2],
            [1, -1, 0],
        ],
        dtype=float,
    )
    expected /= np.linalg.norm(expected, axis=1)[:, None]
    np.testing.assert_allclose(matlab_reference_case.rotation_matrix, expected)
    np.testing.assert_allclose(
        matlab_reference_case.rotation_matrix
        @ matlab_reference_case.rotation_matrix.T,
        np.eye(3),
        atol=1e-14,
    )


def test_k1g_matches_matscipy_anisotropic_reference(matlab_reference_case):
    # Regression value for gamma_s = 1 J/m^2, with the unit conversion from
    # sqrt(GPa J/m^2) to MPa sqrt(m) applied by FractureSimulation.
    assert matlab_reference_case.calculate_k1g(1.0) == pytest.approx(
        0.6897238871051597
    )


def test_kie_matches_supplied_matlab_reference(matlab_reference_case):
    result = matlab_reference_case.calculate_kie(
        unstable_stacking_fault_energy=0.624,
        theta=np.deg2rad(54.7),
        phi=np.deg2rad(54.7),
        return_details=True,
    )

    assert isinstance(result, RiceCriterionResult)
    assert result.critical_stress_intensity == pytest.approx(1.730682503694681)
    assert result.elastic_coefficient == pytest.approx(185.6214165953482)
    assert result.resolved_shear_factor == pytest.approx(0.196647727959703)


def test_zero_fracture_energies_give_zero_intensity(matlab_reference_case):
    assert matlab_reference_case.calculate_k1g(0.0) == 0.0
    assert (
        matlab_reference_case.calculate_kie(
            0.0, np.deg2rad(54.7), np.deg2rad(54.7)
        )
        == 0.0
    )


@pytest.mark.parametrize("energy", [-1.0, np.nan, np.inf])
def test_invalid_surface_energy_is_rejected(matlab_reference_case, energy):
    with pytest.raises(ValueError, match="surface_energy"):
        matlab_reference_case.calculate_k1g(energy)


def test_invalid_crack_geometry_is_rejected():
    stiffness = np.eye(6)
    with pytest.raises(ValueError, match="perpendicular"):
        FractureSimulation(stiffness, (1, 0, 0), (1, 0, 0))


def test_unstable_elastic_constants_are_rejected():
    stiffness = np.eye(6)
    stiffness[0, 0] = -1.0
    with pytest.raises(ValueError, match="positive definite"):
        FractureSimulation(stiffness, (0, 1, 0), (0, 0, 1))


def test_make_crack_sample_uses_matscipy_groups(matlab_reference_case):
    sample = matlab_reference_case.make_crack_sample(
        "Fe",
        2.86,
        (4, 4, 1),
        lattice="bcc",
        boundary_width=(1, 1),
        vacuum=5.0,
    )

    assert len(sample) == 96
    np.testing.assert_array_equal(sample.pbc, (False, False, True))
    assert set(np.unique(sample.arrays["groups"])) == {0, 1}
    assert len(sample.constraints) == 1
    assert isinstance(sample.constraints[0], FixAtoms)
    assert sample.info["crack_lattice"] == "bcc"
    assert sample.info["crack_tip_x"] == pytest.approx(sample.cell[0, 0] / 2)
    assert sample.info["crack_tip_y"] == pytest.approx(sample.cell[1, 1] / 2)


def test_apply_k_field_matches_direct_matscipy_displacement(matlab_reference_case):
    sample = matlab_reference_case.make_crack_sample(
        "Fe", 2.86, (4, 4, 1), lattice="bcc", fix_boundary=False
    )
    original = sample.positions.copy()
    tip_x = sample.info["crack_tip_x"]
    tip_y = sample.info["crack_tip_y"]
    k_i = 0.75
    k_ii = 0.12

    expected_x, expected_y = matlab_reference_case._matscipy_crack.displacements(
        original[:, 0],
        original[:, 1],
        tip_x,
        tip_y,
        100.0 * k_i,
        kII=100.0 * k_ii,
    )
    loaded = matlab_reference_case.apply_k_field(sample, k_i, k_ii=k_ii)

    np.testing.assert_allclose(sample.positions, original)
    np.testing.assert_allclose(loaded.positions[:, 0], original[:, 0] + expected_x)
    np.testing.assert_allclose(loaded.positions[:, 1], original[:, 1] + expected_y)
    np.testing.assert_allclose(loaded.positions[:, 2], original[:, 2])
    np.testing.assert_allclose(
        loaded.arrays["k_field_displacement"][:, :2],
        np.column_stack((expected_x, expected_y)),
    )
    assert loaded.info["K_I_MPa_sqrt_m"] == k_i
    assert loaded.info["K_II_MPa_sqrt_m"] == k_ii


def test_apply_zero_k_field_inplace_does_not_move_atoms(matlab_reference_case):
    sample = matlab_reference_case.make_crack_sample(
        "Fe", 2.86, (3, 3, 1), lattice="bcc", boundary_width=None,
        fix_boundary=False,
    )
    original = sample.positions.copy()
    returned = matlab_reference_case.apply_k_field(sample, 0.0, inplace=True)

    assert returned is sample
    np.testing.assert_allclose(sample.positions, original)
