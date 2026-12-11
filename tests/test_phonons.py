"""Phonon band structure with phonopy and ASE EMT copper."""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

pytest.importorskip("phonopy")

from atomdefectkit import phonons  # noqa: E402
from atomdefectkit.results import PhononResult  # noqa: E402


@pytest.fixture(scope="module")
def result():
    atoms = bulk("Cu", "fcc", a=3.59)
    return phonons.phonon_band_structure(
        atoms, EMT(), band_path=[["G", "X"]], supercell_matrix=np.diag([2, 2, 2]), n_points=5
    )


def test_band_structure_has_one_segment_and_zero_acoustic_modes_at_gamma(result):
    assert result.band_path == [["G", "X"]]
    assert len(result.distances) == len(result.frequencies) == 1
    frequencies = np.asarray(result.frequencies[0])
    assert frequencies.shape == (5, 3)
    assert np.allclose(frequencies[0], 0.0, atol=0.05)
    assert np.all(frequencies[-1] > 1.0)


def test_phonon_result_round_trips_through_json(result, tmp_path):
    path = result.to_json(tmp_path / "bands.json")
    loaded = PhononResult.from_json(path)

    assert loaded.band_path == result.band_path and loaded.formula == "Cu"
    assert np.allclose(loaded.frequencies[0], result.frequencies[0])
    with pytest.warns(DeprecationWarning, match="band_path"):
        assert loaded.labels_path == result.band_path
