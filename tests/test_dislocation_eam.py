"""B2 NiAl dislocation monopoles with the Purja Pun-Mishin 2009 EAM (EAM09).

This is the NiAl potential of La Rosa et al., Acta Mater. 301 (2025) 121561.
The elastic pre-log factors are checked against their Table 2; the relaxation
is a small, loosely converged smoke test.
"""

from pathlib import Path

import numpy as np
import pytest

from atomdefectkit.dislocation import DislocationMonopole
from atomdefectkit.utils.eam import load_eam

#: Uses the packaged W/NiAl EAM potentials; deselect with ``-m "not eam"``.
pytestmark = pytest.mark.eam

POTENTIAL = Path(__file__).parent / "data" / "NiAl_Mishin2009.eam.alloy"

# EAM09 lattice constant (A) and cubic elastic constants (GPa) from
# atomdefectkit.bulk with this potential.
A0 = 2.8318
CIJ = np.zeros((6, 6))
CIJ[:3, :3] = 143.96
np.fill_diagonal(CIJ[:3, :3], 198.11)
CIJ[3, 3] = CIJ[4, 4] = CIJ[5, 5] = 121.96


def load_nial_eam(stride=10):
    """Load the potential with every ``stride``-th tabulated point, for speed."""
    return load_eam(POTENTIAL, kind="eam/alloy", stride=stride)


@pytest.mark.parametrize(
    ("name", "paper_prelog"),
    [("edge_001_110", 0.38), ("screw_001_110", 0.48), ("edge_-111_110", 1.18), ("screw_-111_110", 0.48)],
)
def test_prelog_factor_matches_la_rosa_table_2(name, paper_prelog, tmp_path):
    workflow = DislocationMonopole("NiAl", A0, CIJ, None, name, working_dir=tmp_path)
    assert workflow.pre_log_factor() == pytest.approx(paper_prelog, rel=0.1)


def test_screw_001_relaxes_with_eam(tmp_path):
    calc = load_nial_eam()
    workflow = DislocationMonopole("NiAl", A0, CIJ, calc, "screw_001_110", working_dir=tmp_path)
    built = workflow.build(radius=12.0, line_length=3.0, boundary_width=7.0)
    probe = built.copy()
    probe.calc = calc
    start_energy = probe.get_potential_energy()
    start_fmax = np.linalg.norm(probe.get_forces(), axis=1).max()

    relaxed = workflow.relax(fmax=0.05, max_steps=200)

    assert relaxed.get_potential_energy() < start_energy
    assert np.linalg.norm(relaxed.get_forces(), axis=1).max() < start_fmax


def test_eam_per_atom_energies_sum_to_the_total():
    from ase.build import bulk

    atoms = bulk("NiAl", "cesiumchloride", a=A0).repeat(3)
    atoms.rattle(0.05, seed=1)
    atoms.calc = load_nial_eam()
    energies = atoms.get_potential_energies()
    assert energies.shape == (len(atoms),)
    assert energies.sum() == pytest.approx(atoms.get_potential_energy(), abs=1e-9)


def test_b2_core_energy_from_a_small_monopole(tmp_path):
    from atomdefectkit.b2 import B2Crystal, B2Workflow

    workflow = B2Workflow(B2Crystal(("Ni", "Al"), A0), calculator=load_nial_eam(), working_dir=tmp_path)
    result = workflow.calculate_core_energy(
        "edge_001_110", CIJ, cell={"radius": 14.0, "line_length": 4.0, "boundary_width": 7.0},
        radii=[4.0, 6.0, 8.0, 10.0], fmax=0.05, max_steps=300, relax_line_length=False,
    )
    assert result["core_radius_A"] == 6.0  # La Rosa et al. 2025, NiAl edge a[001]
    assert result["paper_core_energy_eV_per_A"] == 0.80
    assert np.isfinite(result["core_energy_eV_per_A"]) and result["core_energy_eV_per_A"] > 0.0
    curve = np.asarray(result["E_core_curve_eV_per_A"])
    assert np.allclose(curve, np.asarray(result["E_atm_eV_per_A"])
                       - result["pre_log_factor_eV_per_A"] * np.log(np.asarray(result["radius_A"]) / 6.0))
    assert (tmp_path / "dislocation" / "edge_001_110" / "core_energy.csv").is_file()
