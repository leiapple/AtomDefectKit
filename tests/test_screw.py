import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes

from atomdefectkit.screw import (
    BCCScrewDislocation,
    insert_light_element_at_dislocation_core,
)
from atomdefectkit.neb import BCCScrewDislocPeierlsBarrier


class ZeroForceCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] = 0.0
        self.results["forces"] = np.zeros((len(atoms), 3))


def test_insert_light_element_at_open_core_site_preserves_input():
    structure = bulk("Fe", "bcc", a=3.0, cubic=True)
    target = np.array([0.75, 0.75, 0.75])

    decorated = insert_light_element_at_dislocation_core(
        structure,
        light_element="H",
        core_position=target,
        search_radius=0.5,
        grid_spacing=0.25,
        min_host_distance=0.6,
    )

    assert len(structure) == 2
    assert len(decorated) == 3
    assert decorated[-1].symbol == "H"
    assert np.allclose(decorated.positions[-1], target)
    assert decorated.info["core_interstitial_symbol"] == "H"
    assert decorated.info["core_interstitial_host_clearance_A"] >= 0.6


def test_insert_light_element_does_not_normalize_cell_vector():
    structure = bulk("Fe", "bcc", a=3.0, cubic=True)
    structure.set_pbc((True, True, False))
    structure.set_cell(
        [
            [3.0, 0.0, 0.0],
            [0.0, 3.0, -0.2],
            [0.0, 0.0, 2.80404397],
        ],
        scale_atoms=False,
    )
    original_cell = structure.cell.array.copy()

    decorated = insert_light_element_at_dislocation_core(
        structure,
        light_element="H",
        core_position=(0.75, 0.75, 0.75),
        search_radius=0.5,
        grid_spacing=0.25,
        min_host_distance=0.6,
    )

    assert np.array_equal(structure.cell.array, original_cell)
    assert np.array_equal(decorated.cell.array, original_cell)


def test_insert_light_element_searches_away_from_occupied_core():
    structure = bulk("Fe", "bcc", a=3.0, cubic=True)

    decorated = insert_light_element_at_dislocation_core(
        structure,
        light_element="C",
        core_position=(0.0, 0.0, 0.0),
        search_radius=1.0,
        grid_spacing=0.25,
        min_host_distance=0.5,
    )

    assert decorated[-1].symbol == "C"
    assert not np.allclose(decorated.positions[-1], [0.0, 0.0, 0.0])
    assert decorated.info["core_interstitial_host_clearance_A"] >= 0.5


def test_insert_light_element_reports_when_no_safe_site_exists():
    structure = bulk("Fe", "bcc", a=3.0, cubic=True)

    with pytest.raises(ValueError, match="No insertion site"):
        insert_light_element_at_dislocation_core(
            structure,
            light_element="H",
            core_position=(0.0, 0.0, 0.0),
            search_radius=0.0,
            min_host_distance=0.5,
        )


def test_peierls_workflow_inserts_light_element_in_both_endpoints(tmp_path):
    initial = bulk("Fe", "bcc", a=3.0, cubic=True)
    final = initial.copy()
    peierls = BCCScrewDislocPeierlsBarrier(
        initial,
        final,
        Nreplica=5,
        working_dir=tmp_path,
    )

    initial_with_h, final_with_h = peierls.insert_light_element(
        "H",
        initial_core_position=(0.75, 0.75, 0.75),
        final_core_position=(0.75, 0.75, 0.75),
        search_radius=0.5,
        min_host_distance=0.6,
    )

    assert initial_with_h[-1].symbol == "H"
    assert final_with_h[-1].symbol == "H"
    assert initial_with_h.get_chemical_symbols() == final_with_h.get_chemical_symbols()
    assert len(peierls.initial_config) == len(initial) + 1


def test_light_element_neb_preserves_host_positions_and_cell(tmp_path):
    host = bulk("Fe", "bcc", a=3.0, cubic=True)
    initial = insert_light_element_at_dislocation_core(
        host,
        "H",
        core_position=(0.75, 0.75, 0.75),
        search_radius=0.0,
        min_host_distance=0.6,
    )
    final = insert_light_element_at_dislocation_core(
        host,
        "H",
        core_position=(0.75, 0.75, 2.25),
        search_radius=0.0,
        min_host_distance=0.6,
    )
    original_cell = host.cell.array.copy()
    original_host_positions = host.positions.copy()
    peierls = BCCScrewDislocPeierlsBarrier(
        initial,
        final,
        calc=ZeroForceCalculator(),
        Nreplica=3,
        working_dir=tmp_path,
    )

    peierls.relax_light_element_endpoints(fmax=0.01, steps=2)
    images = peierls.run_light_element_neb(fmax=0.02, steps=2)
    _, _, barrier_data = peierls.plot_light_element_diffusion_barrier(
        light_element="H"
    )

    for endpoint in (peierls.initial_config, peierls.final_config):
        assert np.array_equal(endpoint.cell.array, original_cell)
        assert np.array_equal(endpoint.positions[:-1], original_host_positions)
    for image in images:
        assert np.array_equal(image.cell.array, original_cell)
        assert np.array_equal(image.positions[:-1], original_host_positions)
    assert barrier_data.attrs["forward_barrier_eV"] == pytest.approx(0.0)
    assert barrier_data.attrs["reverse_barrier_eV"] == pytest.approx(0.0)


def test_negative_c44_is_clamped_with_warning(tmp_path):
    cij = np.eye(6)
    cij[3, 3] = -5.0

    with pytest.warns(RuntimeWarning, match="Calculated C_44=.*negative"):
        workflow = BCCScrewDislocation(
            element="V",
            lattice_constant=3.0,
            elastic_constant=cij,
            calculator=None,
            working_dir=tmp_path,
        )

    assert workflow.cij[3, 3] == 0.001
    assert cij[3, 3] == -5.0


def test_unstable_cubic_elastic_constants_raise_clear_error(tmp_path):
    cij = np.eye(6)
    cij[0, 0] = 100.0
    cij[0, 1] = 120.0
    cij[3, 3] = 10.0

    workflow = BCCScrewDislocation(
        element="V",
        lattice_constant=3.0,
        elastic_constant=cij,
        calculator=None,
        working_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="mechanically unstable for cubic BCC"):
        workflow.create_dislocation_object()
