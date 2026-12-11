"""PeierlsBarrier as a generic NEB driver: a vacancy hop in EMT copper."""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from atomdefectkit.neb import PeierlsBarrier


@pytest.fixture
def vacancy_hop():
    perfect = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    neighbour = int(np.argsort(perfect.get_distances(0, range(len(perfect)), mic=True))[1])
    initial = perfect.copy()
    del initial[neighbour]
    final = perfect.copy()
    final.positions[0] = perfect.positions[neighbour]
    del final[neighbour]
    return initial, final


def test_vacancy_hop_barrier_is_positive_and_symmetric(vacancy_hop, tmp_path):
    initial, final = vacancy_hop
    neb = PeierlsBarrier(initial, final, EMT(), label="EMT", n_images=5, working_dir=tmp_path, dislocation_count=1)

    images = neb.run_neb(fmax=0.1, max_steps=200, require_same_cell=True)
    barrier = neb.compute_barrier()

    assert len(images) == 5
    assert barrier.label == "EMT" and barrier.reaction_coordinate[-1] == 1.0
    # EMT vacancy migration in Cu is a few hundred meV; the path is symmetric.
    assert 100.0 < barrier.barrier_mev < 1500.0
    assert barrier.energies_mev[0] == pytest.approx(barrier.energies_mev[-1], abs=1.0)
    # Outputs go to <working_dir>/screw_disloc/.
    assert (tmp_path / "screw_disloc" / "neb.traj").is_file()


def test_mismatched_endpoints_are_rejected(vacancy_hop):
    initial, final = vacancy_hop
    with pytest.raises(ValueError, match="equal atom counts"):
        PeierlsBarrier(initial, final[:-1], EMT())
