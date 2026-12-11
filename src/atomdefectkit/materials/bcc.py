"""Body-centred cubic (A2) prototype and the packaged BCC transition metals."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
from ase.build import bulk

from atomdefectkit.materials.base import (
    MATERIAL_REGISTRY,
    CrystalPrototype,
    InterstitialSite,
    Material,
    PhononPath,
    ScrewDislocationGeometry,
    SlipSystem,
    register_material,
    register_prototype,
)


def _build_bcc(species, lattice_constant):
    return bulk(species[0], "bcc", a=lattice_constant, cubic=True)


#: Self-interstitial sites for a conventional cubic cell repeated 4x4x4, in
#: units of a0. Dumbbells are split around supercell atom 1, which sits at
#: (0.5, 0.5, 0.5) a0: that atom moves to the first position and the extra atom
#: goes to the second.
BCC_INTERSTITIALS = {
    "octahedral": InterstitialSite(position=(0.5, 0.5, 0.0)),
    "tetrahedral": InterstitialSite(position=(0.25, 0.5, 0.0)),
    "inter_100": InterstitialSite(position=((0.5, 0.5, 0.2), (0.5, 0.5, 0.8)), dumbbell=True),
    "inter_110": InterstitialSite(position=((0.3, 0.3, 0.5), (0.7, 0.7, 0.5)), dumbbell=True),
    "inter_111": InterstitialSite(position=((0.33, 0.33, 0.33), (0.7, 0.7, 0.7)), dumbbell=True),
}

#: Tetrahedral interstitial sites in one in-plane cell of a traction-separation
#: slab, as fractional ``(u, v, w, surface)``: the default adsorption sites of
#: ``TractionSeparationWorkflow`` for any small adsorbate (H, He, ...).
BCC_SURFACE_TETRAHEDRAL_SITES = (
    (0.37, 0.5, 0.5, "top"),
    (0.37, 0.0, 0.5, "top"),
    (0.37, 0.5, 0.5, "bottom"),
    (0.87, 0.0, 0.5, "bottom"),
)

#: Deprecated name of :data:`BCC_SURFACE_TETRAHEDRAL_SITES`.
BCC_SURFACE_H_SITES = BCC_SURFACE_TETRAHEDRAL_SITES

#: High-symmetry path for the BCC phonon dispersion.
BCC_PHONON = PhononPath(
    special_points={
        "G": (0.0, 0.0, 0.0),
        "H": (0.5, -0.5, 0.5),
        "N": (0.0, 0.0, 0.5),
        "P": (0.25, 0.25, 0.25),
    },
    path=(("N", "G", "H", "P", "G"),),
    supercell=(4, 4, 4),
)

#: Generalized stacking faults: a 1/2<111> translation on {110} and {112}.
BCC_STACKING_FAULTS = {
    "110": SlipSystem(
        plane=(1, -1, 0), direction=(1, 1, -1), translation_fraction=0.5, name="110", layers=30, n_points=20
    ),
    "112": SlipSystem(
        plane=(1, 1, 2), direction=(1, 1, -1), translation_fraction=0.5, name="112", layers=40, n_points=40
    ),
}

#: The 1/2<111>{110} screw dislocation.
BCC_SCREW = ScrewDislocationGeometry(
    burgers=(0.5, 0.5, 0.5),
    line_direction=(0.5, 0.5, 0.5),
    slip_plane=(1, -1, 0),
    glide_direction=(-1, -1, 2),
    shift=(0.0, 0.66666666666667, 0.0),
    conventional_setting="i",
    sizemults=(7, 5.5, 1),
    # Neighbouring Peierls valleys are a0*sqrt(6)/3 apart along <112>.
    peierls_period=float(np.sqrt(6.0) / 3.0),
)

BCC = CrystalPrototype(
    name="bcc",
    builder=_build_bcc,
    n_species=1,
    elastic_symmetry="cubic",
    interstitials=BCC_INTERSTITIALS,
    defect_supercell=(4, 4, 4),
    surfaces=((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2)),
    phonon=BCC_PHONON,
    stacking_faults=BCC_STACKING_FAULTS,
    traction_surfaces=((1, 0, 0), (1, 1, 0)),
    screw=BCC_SCREW,
)
register_prototype(BCC)

#: Initial lattice-parameter guesses (Angstrom) for the packaged BCC references.
#: Seed data for the material registry; read a value with ``get_material("W").initial_a0``.
BCC_INITIAL_A0 = {"V": 2.997, "Nb": 3.307, "Ta": 3.163, "Mo": 3.319, "W": 3.185}


def bcc_material(element: str, initial_a0: float | None = None) -> Material:
    """Deprecated: use ``resolve_material(element, initial_a0, structure="bcc")``.

    Uses the registered material when there is one, otherwise builds an
    unregistered one, which then needs ``initial_a0``.
    """
    warnings.warn(
        'bcc_material is deprecated; use resolve_material(element, initial_a0, structure="bcc")',
        DeprecationWarning,
        stacklevel=2,
    )
    registered = MATERIAL_REGISTRY.get(element.lower())
    if registered is not None and registered.prototype is BCC:
        if initial_a0 is None or initial_a0 == registered.initial_a0:
            return registered
        return replace(registered, initial_a0=initial_a0)
    if initial_a0 is None:
        raise ValueError(f"{element!r} is not a registered BCC material; pass initial_a0.")
    return Material(element, (element,), BCC, initial_a0)


for _element, _a0 in BCC_INITIAL_A0.items():
    register_material(Material(_element, (_element,), BCC, _a0, description=f"BCC {_element}"))
