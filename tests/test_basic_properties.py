"""BasicProperties facade: saving and plotting properties."""


import json

import numpy as np
import pytest
from ase.calculators.emt import EMT

from atomdefectkit import BasicProperties


def test_save_properties_reports_per_atom_values_and_generic_defects(tmp_path):
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    cij = np.eye(6) * 100.0

    path = workflow.save_properties(
        volumes=[40.0, 48.0],
        energies=[-16.0, -20.0],
        elastic_constants=cij,
        surface_energy=[1.5],
        point_defects={"octahedral": 3.0, "vacancy": 1.0},
        millers=[(1, 1, 1)],
        atoms_per_cell=4,
        save_name="props.json",
    )

    data = json.loads(open(path, encoding="utf-8").read())
    assert data["volumes"] == [10.0, 12.0]
    assert data["energies"] == [-4.0, -5.0]
    assert data["Cij"] == cij.tolist()
    assert list(k for k in data if k.endswith("_formation_energy")) == [
        "vacancy_formation_energy",
        "octahedral_formation_energy",
    ]


def test_save_properties_keeps_legacy_keywords_and_rejects_typos(tmp_path):
    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    path = workflow.save_properties([2.0], [-2.0], np.eye(6), [1.0], vacancy_formation_energy=2.5,
                                    miller_indices_list=[(1, 0, 0)])
    data = json.loads(open(path, encoding="utf-8").read())
    assert data["volumes"] == [1.0]  # default: two-atom BCC cell
    assert data["vacancy_formation_energy"] == 2.5

    with pytest.raises(TypeError, match="unexpected keyword"):
        workflow.save_properties([1.0], [1.0], np.eye(6), [1.0], vacancy_energy=2.5)
    with pytest.raises(TypeError, match="point_defects must be a mapping"):
        workflow.save_properties([1.0], [1.0], np.eye(6), [1.0], 2.5)


def test_basic_properties_plot_tolerates_defects_missing_from_other_datasets(tmp_path):
    from atomdefectkit.data import reference_file
    from atomdefectkit.plotting import plot_basic_properties

    workflow = BasicProperties(calculator=EMT(), working_dir=tmp_path)
    path = workflow.save_properties(
        np.linspace(26, 28, 5), -np.linspace(16, 17, 5), np.eye(6), [2.4, 2.3],
        point_defects={"vacancy": 2.5, "crowdion": 3.0},
        millers=[(1, 0, 0), (2, 1, 0)],
    )

    figure = plot_basic_properties({"EMT": path, "DFT": reference_file("V", "basic_properties")},
                                   tmp_path / "comparison.pdf")

    assert (tmp_path / "comparison.pdf").is_file() and figure.endswith("comparison.pdf")
