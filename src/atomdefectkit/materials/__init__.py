"""Crystal prototypes and the material registry.

Register a new material in an existing structure::

    from atomdefectkit.materials import BCC, Material, register_material

    register_material(Material("Cr", ("Cr",), BCC, initial_a0=2.88))

Add a new crystal structure by defining a :class:`CrystalPrototype` (see
``materials/bcc.py`` for a complete example) and registering materials that
use it. Packaged reference data, if any, go in ``atomdefectkit/data/<id>/``.
"""

from dataclasses import replace

from atomdefectkit.materials.b2 import B2, B2_STACKING_FAULTS, build_b2
from atomdefectkit.materials.base import (
    MATERIAL_REGISTRY,
    CrystalPrototype,
    InterstitialSite,
    Material,
    PhononPath,
    ScrewDislocationGeometry,
    SlipSystem,
    as_integer_triplet,
    available_materials,
    get_material,
    register_material,
)
from atomdefectkit.materials.bcc import (
    BCC,
    BCC_INITIAL_A0,
    BCC_INTERSTITIALS,
    BCC_PHONON,
    BCC_SCREW,
    BCC_STACKING_FAULTS,
    BCC_SURFACE_H_SITES,
    bcc_material,
)

__all__ = [
    "B2",
    "B2_STACKING_FAULTS",
    "BCC",
    "BCC_INITIAL_A0",
    "BCC_INTERSTITIALS",
    "BCC_PHONON",
    "BCC_SCREW",
    "BCC_STACKING_FAULTS",
    "BCC_SURFACE_H_SITES",
    "MATERIAL_REGISTRY",
    "CrystalPrototype",
    "InterstitialSite",
    "Material",
    "PhononPath",
    "ScrewDislocationGeometry",
    "SlipSystem",
    "as_integer_triplet",
    "available_materials",
    "bcc_material",
    "build_b2",
    "get_material",
    "register_material",
    "resolve_material",
]


def resolve_material(material, initial_a0: float | None = None) -> Material:
    """Return ``material`` as a :class:`~atomdefectkit.materials.base.Material`, optionally with a new ``initial_a0``.

    A string is looked up in the registry; an unregistered element symbol is
    treated as a BCC metal, which keeps the element-symbol APIs working.
    """
    if isinstance(material, str):
        registered = MATERIAL_REGISTRY.get(material.lower())
        if registered is None:
            return bcc_material(material, initial_a0)
        material = registered
    elif not isinstance(material, Material):
        raise TypeError(f"Expected a Material or a material id, got {type(material).__name__}.")
    if initial_a0 is not None and initial_a0 != material.initial_a0:
        return replace(material, initial_a0=initial_a0)
    return material
