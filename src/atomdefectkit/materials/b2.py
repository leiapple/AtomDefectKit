"""Ordered B2 (CsCl) prototype for AB compounds."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from atomdefectkit.materials.base import (
    CrystalPrototype,
    DislocationGeometry,
    Material,
    SlipSystem,
    register_material,
    register_prototype,
)


def build_b2(species, lattice_constant) -> Atoms:
    """Build the two-atom B2 cell: species A at the origin, B at the body centre.

    The cell carries a ``b2_sublattice`` array (0 for A, 1 for B) that survives
    ``Atoms.repeat``.
    """
    atoms = Atoms(
        symbols=list(species),
        scaled_positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
        cell=np.eye(3) * lattice_constant,
        pbc=True,
    )
    atoms.new_array("b2_sublattice", np.array([0, 1], dtype=np.int8))
    atoms.info.update(
        {
            "crystal_structure": "B2",
            "b2_sublattice_0": species[0],
            "b2_sublattice_1": species[1],
        }
    )
    return atoms


#: Slab gamma-line paths computed by ``scripts/run_b2_grace.py`` (older driver).
B2_STACKING_FAULTS = {
    "{011}<100>": SlipSystem(plane=(0, 1, 1), direction=(1, 0, 0), translation_fraction=1.0, name="{011}<100>"),
    "{1-10}<111>": SlipSystem(plane=(1, -1, 0), direction=(1, 1, 1), translation_fraction=1.0, name="{1-10}<111>"),
}

#: (110) gamma surface of La Rosa et al. (2025), Appendix A.1 and Fig. A.9:
#: in-plane periods a[001] and a[1-10], 40 layers in a tilt cell.
B2_GAMMA_SURFACE_PLANE = (1, 1, 0)
B2_GAMMA_SURFACE_VECTORS = ((0, 0, 1), (1, -1, 0))

#: Gamma paths of La Rosa et al. (2025), Fig. 2, as fractional end points
#: ``(u, v)`` of ``u * a[001] + v * a[1-10]``. The 1/2[1-11] APB sits at the
#: middle of the ``[1-11]`` path.
B2_GAMMA_PATHS = {
    "[001]": (1.0, 0.0),
    "[1-10]": (0.0, 1.0),
    "[1-11]": (1.0, 1.0),
}

#: Fractional position of the 1/2<111> APB on the (110) gamma surface.
B2_APB_POSITION = (0.5, 0.5)

_SOURCE = "La Rosa et al., Acta Mater. 301 (2025) 121561, Fig. 3 and Table A.7"

#: The four (110) dislocations of La Rosa et al. 2025 (Fig. 3): a[001] and
#: a[-111], each as edge and screw. The a[-111] dislocations can split into two
#: a/2[-111] superpartials bounded by an APB ribbon. ``shift`` places the core
#: between (110) planes and, for the screws, at the centre of the square
#: ([001]) or triangle ([-111]) of atom columns.
B2_DISLOCATIONS = {
    "edge_001_110": DislocationGeometry(
        burgers=(0, 0, 1),
        line_direction=(-1, 1, 0),
        slip_plane=(1, 1, 0),
        shift=(0.25, 0.25, 0.0),
        glide_period=1.0,
        name="edge_001_110",
        description=f"Edge (110)[001], line [-110]. {_SOURCE}",
    ),
    "screw_001_110": DislocationGeometry(
        burgers=(0, 0, 1),
        line_direction=(0, 0, 1),
        slip_plane=(1, 1, 0),
        shift=(0.25, 0.25, 0.0),
        glide_period=float(np.sqrt(2.0) / 2.0),
        name="screw_001_110",
        description=f"Screw (110)[001], line [001]. {_SOURCE}",
    ),
    "edge_-111_110": DislocationGeometry(
        burgers=(-1, 1, 1),
        line_direction=(-1, 1, -2),
        slip_plane=(1, 1, 0),
        shift=(0.0, 0.25, 0.0),
        partial_burgers=(-0.5, 0.5, 0.5),
        glide_period=float(np.sqrt(3.0) / 2.0),
        name="edge_-111_110",
        description=f"Edge (110)[-111], line [-11-2]. {_SOURCE}",
    ),
    "screw_-111_110": DislocationGeometry(
        burgers=(-1, 1, 1),
        line_direction=(-1, 1, 1),
        slip_plane=(1, 1, 0),
        shift=(-1.0 / 6.0, -1.0 / 6.0, 0.0),
        partial_burgers=(-0.5, 0.5, 0.5),
        glide_period=float(np.sqrt(6.0) / 3.0),
        name="screw_-111_110",
        description=f"Screw (110)[-111], line [-111]. {_SOURCE}",
    ),
}

#: Monopole cells of La Rosa et al. 2025, Table A.7, in nm, as
#: ``(line length, size along glide, size along the plane normal)``. The paper
#: puts the line along X and the normal along Z; here the line is along z.
#: Atoms beyond a 28 nm radius were held fixed.
LA_ROSA_2025_MONOPOLE_CELLS = {
    "CoTi": {
        "edge_001_110": (1.6, 60.0, 60.0),
        "screw_001_110": (1.8, 80.0, 80.0),
        "edge_-111_110": (2.1, 61.0, 60.0),
        "screw_-111_110": (1.5, 60.0, 61.0),
    },
    "FeAl": {
        "edge_001_110": (1.7, 60.0, 60.0),
        "screw_001_110": (1.8, 80.0, 80.0),
        "edge_-111_110": (2.1, 61.0, 60.0),
        "screw_-111_110": (1.5, 80.0, 80.0),
    },
    "NiAl": {
        "edge_001_110": (1.6, 60.0, 60.0),
        "screw_001_110": (1.7, 60.0, 60.0),
        "edge_-111_110": (2.1, 61.0, 60.0),
        "screw_-111_110": (2.0, 61.0, 60.0),
    },
}

#: Radius (nm) of the mobile region in La Rosa et al. 2025; atoms outside are fixed.
LA_ROSA_2025_MOBILE_RADIUS_NM = 28.0

#: Core radii r_core (Angstrom) of La Rosa et al. 2025, Figs. A.10-A.12: the
#: radius beyond which E_atm(R) - E(beta) ln(R / r_core) is constant.
LA_ROSA_2025_CORE_RADII_A = {
    "CoTi": {"edge_001_110": 6.0, "screw_001_110": 18.0, "edge_-111_110": 36.0, "screw_-111_110": 31.0},
    "FeAl": {"edge_001_110": 3.0, "screw_001_110": 15.0, "edge_-111_110": 18.0, "screw_-111_110": 11.0},
    "NiAl": {"edge_001_110": 6.0, "screw_001_110": 14.0, "edge_-111_110": 19.0, "screw_-111_110": 8.0},
}

#: Core energies E_core (eV/Angstrom) of La Rosa et al. 2025, Table 2 and
#: Figs. A.10-A.12, from EAM/MEAM monopoles (the potentials named there).
LA_ROSA_2025_CORE_ENERGIES_EV_PER_A = {
    "CoTi": {"edge_001_110": 0.90, "screw_001_110": 1.60, "edge_-111_110": 3.86, "screw_-111_110": 2.40},
    "FeAl": {"edge_001_110": 0.41, "screw_001_110": 0.99, "edge_-111_110": 1.74, "screw_-111_110": 0.66},
    "NiAl": {"edge_001_110": 0.80, "screw_001_110": 1.30, "edge_-111_110": 2.65, "screw_-111_110": 0.90},
}

B2 = CrystalPrototype(
    name="b2",
    builder=build_b2,
    n_species=2,
    elastic_symmetry="cubic",
    surfaces=((1, 0, 0), (1, 1, 0)),
    stacking_faults=B2_STACKING_FAULTS,
    dislocations=B2_DISLOCATIONS,
)
register_prototype(B2)

#: Starting lattice constants (Angstrom) for the B2 compounds in the GRACE guide,
#: as ``(corner species, body-centre species, a0)``. They are starting guesses only and
#: seed the material registry; read a value with ``get_material("NiAl").initial_a0``.
B2_COMPOUNDS = {
    "NiAl": ("Ni", "Al", 2.88),
    "CoTi": ("Co", "Ti", 3.00),
    "FeAl": ("Fe", "Al", 2.90),
}

for _id, (_a, _b, _a0) in B2_COMPOUNDS.items():
    register_material(Material(_id, (_a, _b), B2, _a0, description=f"B2 {_id}"))
