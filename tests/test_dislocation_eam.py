"""B2 NiAl dislocation monopoles with the Purja Pun-Mishin 2009 EAM (EAM09).

This is the NiAl potential of La Rosa et al., Acta Mater. 301 (2025) 121561.
The elastic pre-log factors are checked against their Table 2; the relaxation
is a small, loosely converged smoke test.
"""

from pathlib import Path

import numpy as np
import pytest
from matscipy.calculators.eam import EAM
from matscipy.calculators.eam.calculator import _make_splines
from matscipy.calculators.eam.io import read_eam

from atomdefectkit.dislocation import DislocationMonopole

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
    """Load EAM09 with every ``stride``-th tabulated point, for speed."""
    _, params, F, f, rep = read_eam(str(POTENTIAL), kind="eam/alloy")
    dr = params.distance_grid_spacing * stride
    return EAM(
        atomic_numbers=params.atomic_numbers,
        F=_make_splines(params.density_grid_spacing * stride, F[..., ::stride]),
        f=_make_splines(dr, f[..., ::stride]),
        rep=_make_splines(dr, rep[..., ::stride]),
        cutoff=params.cutoff,
    )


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
