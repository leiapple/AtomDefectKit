"""Surface and point-defect energies with ASE EMT copper."""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from atomdefectkit import point_defects, surfaces


@pytest.fixture(scope="module")
def copper():
    return bulk("Cu", "fcc", a=3.59, cubic=True)


def test_surface_energies_relax_the_bulk_once_and_match_single_surfaces(copper, tmp_path):
    prefix = str(tmp_path / "surface")
    result = surfaces.surface_energies(copper, EMT(), [(1, 0, 0), (1, 1, 1)], n_layers=4, logfile_prefix=prefix)

    assert sorted(path.name for path in tmp_path.glob("surface_bulk_*")) == [
        "surface_bulk_bfgs_relax.log", "surface_bulk_fire_relax.log",
    ]
    single = surfaces.surface_energy(copper, EMT(), (1, 1, 1), n_layers=4)
    assert result.energies[(1, 1, 1)] == pytest.approx(single)
    assert 0.5 < result.energies[(1, 1, 1)] < result.energies[(1, 0, 0)] < 3.0


def test_given_bulk_energy_is_used(copper):
    reference = surfaces.bulk_energy_per_atom(copper, EMT())
    shifted = surfaces.surface_energy(copper, EMT(), (1, 0, 0), n_layers=4, bulk_energy=reference + 0.1)
    plain = surfaces.surface_energy(copper, EMT(), (1, 0, 0), n_layers=4, bulk_energy=reference)
    # A higher bulk reference lowers the surface energy.
    assert shifted < plain


def test_vacancy_energy_with_and_without_a_shared_perfect_energy(copper):
    perfect = point_defects.perfect_supercell_energy(copper, EMT(), (2, 2, 2))
    shared = point_defects.vacancy_formation_energy(copper, EMT(), supercell=(2, 2, 2), perfect_energy=perfect)
    own = point_defects.vacancy_formation_energy(copper, EMT(), supercell=(2, 2, 2))

    assert shared == pytest.approx(own)
    assert 0.5 < own < 2.0
    assert np.isfinite(perfect)
