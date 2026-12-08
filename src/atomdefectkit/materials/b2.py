"""Ordered B2 (CsCl) prototype for AB compounds."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from atomdefectkit.materials.base import (
    CrystalPrototype,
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


#: Gamma-line paths computed by ``scripts/run_b2_grace.py``.
B2_STACKING_FAULTS = {
    "{011}<100>": SlipSystem(plane=(0, 1, 1), direction=(1, 0, 0), translation_fraction=1.0, name="{011}<100>"),
    "{1-10}<111>": SlipSystem(plane=(1, -1, 0), direction=(1, 1, 1), translation_fraction=1.0, name="{1-10}<111>"),
}

B2 = CrystalPrototype(
    name="b2",
    builder=build_b2,
    n_species=2,
    elastic_symmetry="cubic",
    surfaces=((1, 0, 0), (1, 1, 0)),
    stacking_faults=B2_STACKING_FAULTS,
)
register_prototype(B2)

#: Starting lattice constants (Angstrom) for the B2 compounds in the GRACE guide,
#: as ``(corner species, body-centre species, a0)``. They are starting guesses only.
B2_COMPOUNDS = {
    "NiAl": ("Ni", "Al", 2.88),
    "CoTi": ("Co", "Ti", 3.00),
    "FeAl": ("Fe", "Al", 2.90),
}

for _id, (_a, _b, _a0) in B2_COMPOUNDS.items():
    register_material(Material(_id, (_a, _b), B2, _a0, description=f"B2 {_id}"))
