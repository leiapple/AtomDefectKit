import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from atomdefectkit import TractionSeparationCurve, TractionSeparationWorkflow
from atomdefectkit.results import TractionSeparationResult, _integrate_trapezoid, midpoint_tractions
from atomdefectkit.units import EV_PER_A3_TO_GPA, GPA_A_TO_J_PER_M2


def test_traction_separation_curve_reports_peak_and_work_of_separation():
    curve = TractionSeparationCurve.from_arrays(
        separations=[0.0, 1.0, 2.0],
        energies=[0.0, 2.0, 1.0],
        area=2.0,
    )

    separations, tractions = curve.tractions()
    assert np.allclose(separations, [0.0, 0.5, 1.5])
    assert np.allclose(tractions, np.array([0.0, 1.0, -0.5]) * EV_PER_A3_TO_GPA)
    assert curve.sigma_max_gpa == pytest.approx(EV_PER_A3_TO_GPA)
    # Integral of the tractions = (E_end - E_0) / area, halved for two surfaces.
    expected = _integrate_trapezoid(tractions, separations) * GPA_A_TO_J_PER_M2 / 2
    assert curve.surface_energy_j_per_m2 == pytest.approx(expected)


def test_curve_tractions_match_the_workflow_result():
    separations, energies, area = [0.0, 0.5, 1.0, 2.0], [0.0, 0.4, 0.6, 0.7], 6.0
    curve = TractionSeparationCurve.from_arrays(separations, energies, area=area)
    mid, tractions = midpoint_tractions(separations, energies, area)
    result = TractionSeparationResult(
        np.asarray(separations), np.asarray(energies), area, midpoint_separations=mid, tractions=tractions
    )
    assert result.curve.sigma_max_gpa == result.sigma_max_gpa
    assert curve.surface_energy_j_per_m2 == pytest.approx(result.surface_energy_j_per_m2)


def test_curve_without_area_has_no_tractions_and_old_methods_warn():
    curve = TractionSeparationCurve.from_arrays([0.0, 1.0, 2.0], [0.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="area"):
        curve.tractions()
    with pytest.warns(DeprecationWarning, match="tractions"):
        assert np.allclose(curve.traction(), [2.0, 0.5, -1.0])
    with pytest.warns(DeprecationWarning, match="sigma_max_gpa"):
        assert curve.peak_traction() == 2.0
    with pytest.warns(DeprecationWarning, match="surface_energy_j_per_m2"):
        assert curve.work_of_separation() == 2.0


@pytest.mark.parametrize("surface", [(0, 0, 0), (1.5, 0, 0), (1, 0)])
def test_traction_separation_workflow_rejects_invalid_surface(surface):
    atoms = bulk("W", "bcc", a=3.2, cubic=True)

    with pytest.raises(ValueError, match="miller must be a non-zero integer triplet"):
        TractionSeparationWorkflow(atoms=atoms, calculator=None, miller=surface)


def test_traction_separation_workflow_accepts_any_miller_index():
    atoms = bulk("W", "bcc", a=3.2, cubic=True)

    workflow = TractionSeparationWorkflow(atoms=atoms, calculator=None, miller=[1, 1, 2])

    assert workflow.miller == (1, 1, 2)


def test_integrate_trapezoid_matches_numpy_trapezoid():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 2.0, 0.0])

    assert _integrate_trapezoid(y, x) == np.trapezoid(y, x)


def test_curve_accepts_old_keyword_names_with_a_warning():
    with pytest.warns(DeprecationWarning, match="'separation' is deprecated"):
        curve = TractionSeparationCurve.from_arrays(separation=[0.0, 1.0], energy=[0.0, 1.0])
    with pytest.warns(DeprecationWarning, match="separation is deprecated"):
        assert np.allclose(curve.separation, [0.0, 1.0])


def test_traction_separation_adsorbate_is_configurable(tmp_path):
    slab = Atoms("W2", positions=[[0, 0, 1.0], [0, 0, 5.0]], cell=[3, 3, 6], pbc=True)
    workflow = TractionSeparationWorkflow(slab, None, adsorbate="O", working_dir=tmp_path)
    sites = [{"pos": np.array([0.0, 0.0, 2.0])}, {"pos": np.array([0.0, 0.0, 4.0])}]

    decorated = workflow.add_adsorbates(slab, 2, sites[:1], sites[1:])

    assert decorated.get_chemical_symbols().count("O") == 2
    assert TractionSeparationWorkflow.count_surface_adsorbates(decorated, z_tol=1.6, adsorbate="O") == (1, 1)
    assert TractionSeparationWorkflow.count_surface_adsorbates(decorated, z_tol=1.6) == (0, 0)
