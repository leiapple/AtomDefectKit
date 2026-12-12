"""Crystal prototypes and the material registry.

Register a new material in an existing structure::

    from atomdefectkit.materials import BCC, Material, register_material

    register_material(Material("Cr", ("Cr",), BCC, initial_a0=2.88))

Add a new crystal structure by defining a :class:`CrystalPrototype` (see
``materials/bcc.py`` for a complete example) and registering materials that
use it. Packaged reference data, if any, go in ``atomdefectkit/data/<id>/``.
"""

from dataclasses import replace

from ase.formula import Formula

from atomdefectkit.materials.b2 import (
    B2,
    B2_APB_POSITION,
    B2_COMPOUNDS,
    B2_DISLOCATIONS,
    B2_GAMMA_PATHS,
    B2_GAMMA_SURFACE_PLANE,
    B2_GAMMA_SURFACE_VECTORS,
    B2_STACKING_FAULTS,
    LA_ROSA_2025_CORE_ENERGIES_EV_PER_A,
    LA_ROSA_2025_CORE_RADII_A,
    LA_ROSA_2025_MOBILE_RADIUS_NM,
    LA_ROSA_2025_MONOPOLE_CELLS,
    build_b2,
)
from atomdefectkit.materials.base import (
    MATERIAL_REGISTRY,
    PROTOTYPE_REGISTRY,
    CrystalPrototype,
    DislocationGeometry,
    InterstitialSite,
    Material,
    PhononPath,
    ScrewDislocationGeometry,
    SlipSystem,
    as_integer_triplet,
    available_materials,
    available_prototypes,
    get_material,
    get_prototype,
    register_material,
    register_prototype,
)
from atomdefectkit.materials.bcc import (
    BCC,
    BCC_INITIAL_A0,
    BCC_INTERSTITIALS,
    BCC_PHONON,
    BCC_SCREW,
    BCC_STACKING_FAULTS,
    BCC_SURFACE_H_SITES,
    BCC_SURFACE_TETRAHEDRAL_SITES,
    bcc_material,
)

__all__ = [
    "B2",
    "B2_APB_POSITION",
    "B2_COMPOUNDS",
    "B2_DISLOCATIONS",
    "B2_GAMMA_PATHS",
    "B2_GAMMA_SURFACE_PLANE",
    "B2_GAMMA_SURFACE_VECTORS",
    "B2_STACKING_FAULTS",
    "BCC",
    "BCC_INITIAL_A0",
    "BCC_INTERSTITIALS",
    "BCC_PHONON",
    "BCC_SCREW",
    "BCC_STACKING_FAULTS",
    "BCC_SURFACE_H_SITES",
    "BCC_SURFACE_TETRAHEDRAL_SITES",
    "LA_ROSA_2025_CORE_ENERGIES_EV_PER_A",
    "LA_ROSA_2025_CORE_RADII_A",
    "LA_ROSA_2025_MOBILE_RADIUS_NM",
    "LA_ROSA_2025_MONOPOLE_CELLS",
    "MATERIAL_REGISTRY",
    "PROTOTYPE_REGISTRY",
    "CrystalPrototype",
    "DislocationGeometry",
    "InterstitialSite",
    "Material",
    "PhononPath",
    "ScrewDislocationGeometry",
    "SlipSystem",
    "as_integer_triplet",
    "available_materials",
    "available_prototypes",
    "bcc_material",
    "build_b2",
    "get_material",
    "get_prototype",
    "register_material",
    "register_prototype",
    "resolve_material",
    "species_from_formula",
]


def species_from_formula(formula: str) -> tuple[str, ...]:
    """Return the species of ``formula`` in order of appearance, e.g. ``"NiAl" -> ("Ni", "Al")``.

    Raises:
        ValueError: If the formula cannot be read or has more than one atom of a
            species, e.g. ``"Ni3Al"``; pass ``species`` explicitly for those.
    """
    try:
        counts = Formula(formula).count()
    except ValueError as exc:
        raise ValueError(f"Cannot read chemical species from {formula!r}: {exc}") from None
    if not counts or any(count != 1 for count in counts.values()):
        raise ValueError(
            f"Cannot read species from {formula!r}: write one atom per species in prototype order, e.g. 'NiAl'."
        )
    return tuple(counts)


def resolve_material(
    material,
    initial_a0: float | None = None,
    structure: str | None = None,
    species=None,
) -> Material:
    """Return ``material`` as a :class:`~atomdefectkit.materials.base.Material`, optionally with a new ``initial_a0``.

    A string is looked up in the registry. An unregistered string needs
    ``initial_a0`` and becomes a material of ``structure`` (default ``"bcc"``),
    with ``species`` read from the formula in order, e.g. ``"NiAl"`` in B2
    puts Ni on the cube corners and Al at the body centre.

    Args:
        material: Material, or a material id / formula.
        initial_a0: Starting lattice constant in Angstrom.
        structure: Crystal prototype name, see :func:`available_prototypes`.
            For a registered material it must match the registered structure.
        species: Species in the prototype's order; overrides the formula.

    Raises:
        ValueError: For a structure mismatch, an unknown structure, missing
            ``initial_a0`` or the wrong number of species.
    """
    if structure is not None:
        try:
            prototype = get_prototype(structure)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from None
    if isinstance(material, str):
        registered = MATERIAL_REGISTRY.get(material.lower())
        if registered is None:
            if initial_a0 is None:
                hint = " and its structure (default bcc)" if structure is None else ""
                raise ValueError(f"{material!r} is not a registered material; pass initial_a0{hint}.")
            prototype = BCC if structure is None else prototype
            species = tuple(species) if species is not None else species_from_formula(material)
            return Material(material, species, prototype, initial_a0)
        material = registered
    elif not isinstance(material, Material):
        raise TypeError(f"Expected a Material or a material id, got {type(material).__name__}.")
    if structure is not None and material.prototype is not prototype:
        raise ValueError(
            f"{material.id!r} is registered as {material.structure}, not {prototype.name}; "
            "use another id for a different structure."
        )
    if initial_a0 is not None and initial_a0 != material.initial_a0:
        return replace(material, initial_a0=initial_a0)
    return material
