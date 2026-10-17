"""Smoke tests for random BCC alloy bulk properties (W EAM with a scaled fake solute)."""

import numpy as np
import pytest
from test_interaction import A0_W, w_with_fake_solute

from atomdefectkit.alloy_bulk import (
    AlloyBulkProperties,
    isotropic_elastic_constants,
    random_bcc_alloy,
    species_counts,
    vegard_average,
)


def test_random_cells_are_reproducible_and_exact():
    first = random_bcc_alloy({"W": 80, "Ta": 20}, 3.2, (3, 3, 3), seed=7)
    again = random_bcc_alloy({"W": 0.8, "Ta": 0.2}, 3.2, (3, 3, 3), seed=7)
    other = random_bcc_alloy({"W": 0.8, "Ta": 0.2}, 3.2, (3, 3, 3), seed=8)

    assert first.get_chemical_symbols() == again.get_chemical_symbols()
    assert first.get_chemical_symbols() != other.get_chemical_symbols()
    assert first.get_chemical_symbols().count("Ta") == species_counts({"W": 0.8, "Ta": 0.2}, 54)["Ta"] == 11


def test_isotropic_constants_reproduce_baruffi_table_ii():
    elemental = {"W": np.array([533.0, 205.0, 163.0]), "Ta": np.array([266.0, 158.0, 87.0])}
    for c_ta, mu_table in ((0.2, 144), (0.4, 126), (0.5, 116)):
        c11, c12, c44 = vegard_average({"W": 1 - c_ta, "Ta": c_ta}, elemental)
        cij = np.zeros((6, 6))
        cij[:3, :3] = c12
        np.fill_diagonal(cij[:3, :3], c11)
        cij[3, 3] = c44
        mu, nu = isotropic_elastic_constants(cij)
        assert mu == pytest.approx(mu_table, abs=1.0)
        assert nu == pytest.approx(0.3, abs=0.015)


@pytest.fixture(scope="module")
def alloy(tmp_path_factory):
    return AlloyBulkProperties(["W", "Ta"], calculator=w_with_fake_solute(73), size=(2, 2, 2), n_configs=2,
                               initial_lattice_constants={"W": A0_W, "Ta": A0_W}, fmax=0.01,
                               working_dir=tmp_path_factory.mktemp("alloy"))


def test_alloy_bulk_inputs_are_finite(alloy):
    result = alloy.edge_inputs({"W": 0.75, "Ta": 0.25}, step=0.125)

    assert np.isfinite(result["lattice"]["a_A"])
    assert all(np.isfinite(list(result["misfit_volumes_A3"].values())))
    assert sum(c * result["misfit_volumes_A3"][e] for e, c in result["composition"].items()) == pytest.approx(
        0.0, abs=0.02)
    assert result["elastic"]["alloy"]["C11_GPa"] > result["elastic"]["alloy"]["C12_GPa"] > 0
    assert np.isfinite(result["delta"]) and np.isfinite(result["delta_vegard"])


@pytest.mark.parametrize("element", ["W", "Ta"])
def test_pure_limits_match_the_elements(alloy, element):
    lattice = alloy.lattice_parameter({element: 1.0})
    misfit = alloy.misfit_volumes({element: 1.0}).set_index("element")

    assert lattice["a_A"] == pytest.approx(alloy.elemental(element)["a0"], abs=2e-3)
    assert misfit.loc[element, "dV_vegard_A3"] == pytest.approx(0.0, abs=1e-9)
