"""Data classes that describe crystal structures and materials.

A :class:`CrystalPrototype` holds everything that depends on the crystal
structure only: how to build the conventional cell, which interstitial sites,
surfaces and slip systems to study, the phonon band path and the screw
dislocation geometry. A :class:`~atomdefectkit.materials.base.Material` combines a prototype with chemical
species and a starting lattice constant.

Workflows read these objects instead of hard-coding BCC geometry, so a new
material is a :func:`register_material` call and a new crystal structure is a
new prototype; neither needs changes to the workflow code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

Miller = tuple[int, int, int]


def as_integer_triplet(values: Sequence[int], name: str) -> Miller:
    """Return ``values`` as a non-zero integer triplet, or raise ``ValueError``."""
    vector = np.asarray(values)
    if vector.shape != (3,) or not np.all(vector == np.round(vector)) or not np.any(vector):
        raise ValueError(f"{name} must be a non-zero integer triplet.")
    return tuple(int(value) for value in vector)


def _reduced_integer_vector(values: Sequence[int]) -> Miller:
    vector = np.asarray(values, dtype=int)
    divisor = math.gcd(*[abs(int(value)) for value in vector if value])
    if divisor:
        vector //= divisor
    return tuple(int(value) for value in vector)


def _float_triplet(values: Sequence[float], name: str) -> tuple[float, float, float]:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    return tuple(float(value) for value in vector)


def _frozen_mapping(values: Mapping | None) -> Mapping:
    return MappingProxyType(dict(values or {}))


@dataclass(frozen=True)
class SlipSystem:
    """A slip translation expressed in conventional cubic lattice coordinates.

    ``translation_fraction`` multiplies ``a0 * direction``. For example,
    ``direction=(1, 1, 1)`` and ``translation_fraction=0.5`` is a 1/2<111>
    translation.

    Args:
        plane: Slip-plane Miller index.
        direction: Slip direction; must lie in the plane.
        translation_fraction: Translation length in units of ``a0 * |direction|``.
        name: Label used in output paths and legends.
        layers: Default number of slab layers for a stacking-fault calculation.
        n_points: Default number of sliding increments along the path.
    """

    plane: Miller
    direction: Miller
    translation_fraction: float = 1.0
    name: str | None = None
    layers: int | None = None
    n_points: int | None = None

    def __post_init__(self) -> None:
        plane = as_integer_triplet(self.plane, "plane")
        direction = as_integer_triplet(self.direction, "direction")
        if np.dot(plane, direction) != 0:
            raise ValueError("Slip direction must lie in the slip plane.")
        if not np.isfinite(self.translation_fraction) or self.translation_fraction <= 0.0:
            raise ValueError("translation_fraction must be a positive finite number.")
        if self.layers is not None and self.layers < 1:
            raise ValueError("layers must be a positive integer.")
        if self.n_points is not None and self.n_points < 1:
            raise ValueError("n_points must be a positive integer.")
        object.__setattr__(self, "plane", plane)
        object.__setattr__(self, "direction", direction)

    @property
    def transverse_direction(self) -> Miller:
        """Return a reduced second in-plane vector for slab construction."""
        return _reduced_integer_vector(np.cross(self.plane, self.direction))

    def translation_distance(self, lattice_constant: float) -> float:
        """Return the scalar used with the integer direction by the stacking-fault workflow."""
        return float(lattice_constant) * self.translation_fraction

    def burgers_magnitude(self, lattice_constant: float) -> float:
        """Return the translation length in Angstrom."""
        direction_norm = np.linalg.norm(np.asarray(self.direction, dtype=float))
        return self.translation_distance(lattice_constant) * direction_norm


@dataclass(frozen=True)
class InterstitialSite:
    """An interstitial configuration in a repeated conventional cell.

    Positions are Cartesian coordinates in units of the lattice constant.

    Args:
        position: One position, or two for a dumbbell.
        dumbbell: If True, the host atom ``host_index`` moves to the first
            position and the extra atom goes to the second.
        host_index: Supercell atom split into the dumbbell.
        species: Inserted species. ``None`` uses the material's first species.
        label: Plot label. Defaults to a title-cased version of the site name.
    """

    position: tuple
    dumbbell: bool = False
    host_index: int = 1
    species: str | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        positions = np.asarray(self.position, dtype=float)
        expected = (2, 3) if self.dumbbell else (3,)
        if positions.shape != expected or not np.all(np.isfinite(positions)):
            kind = "two positions" if self.dumbbell else "one position"
            raise ValueError(f"Interstitial site needs {kind} with three finite coordinates.")
        as_floats = positions.tolist()
        object.__setattr__(self, "position", tuple(map(tuple, as_floats)) if self.dumbbell else tuple(as_floats))

    def cartesian(self, lattice_constant: float) -> np.ndarray:
        """Return the site position(s) in Angstrom."""
        return float(lattice_constant) * np.asarray(self.position, dtype=float)


@dataclass(frozen=True)
class PhononPath:
    """High-symmetry points and band path for a phonon dispersion.

    ``special_points=None`` lets ASE derive the points from the primitive cell.
    """

    special_points: Mapping[str, tuple[float, float, float]] | None = None
    path: tuple[tuple[str, ...], ...] | None = None
    supercell: tuple[int, int, int] = (3, 3, 3)

    def __post_init__(self) -> None:
        if self.special_points is not None:
            object.__setattr__(self, "special_points", _frozen_mapping(self.special_points))
        if self.path is not None:
            object.__setattr__(self, "path", tuple(tuple(segment) for segment in self.path))

    @property
    def labels_path(self) -> list[list[str]] | None:
        """Return the band path in the nested-list form used by the phonon workflow."""
        return None if self.path is None else [list(segment) for segment in self.path]

    @property
    def supercell_matrix(self) -> np.ndarray:
        """Diagonal 3x3 supercell matrix built from ``supercell``."""
        return np.diag(self.supercell)


@dataclass(frozen=True)
class ScrewDislocationGeometry:
    """Screw-dislocation geometry passed to :class:`atomman.defect.Dislocation`.

    Vectors are in conventional-cell lattice coordinates.

    Args:
        burgers: Burgers vector, e.g. ``(0.5, 0.5, 0.5)`` for BCC 1/2<111>.
        line_direction: Dislocation line direction.
        slip_plane: Slip-plane normal.
        glide_direction: In-plane glide direction used for the core trajectory.
        shift: atomman ``shift`` that places the core between atom columns.
        conventional_setting: atomman conventional setting, e.g. ``"i"`` for body-centred.
        sizemults: Supercell multiples for the dipole cell.
        peierls_period: Distance between neighbouring Peierls valleys, in units of ``a0``.
    """

    burgers: tuple[float, float, float]
    line_direction: tuple[float, float, float]
    slip_plane: tuple[float, float, float]
    glide_direction: tuple[float, float, float]
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    conventional_setting: str = "p"
    sizemults: tuple[float, float, float] = (7, 5.5, 1)
    peierls_period: float = 1.0

    def __post_init__(self) -> None:
        for name in ("burgers", "line_direction", "slip_plane", "glide_direction", "shift", "sizemults"):
            object.__setattr__(self, name, _float_triplet(getattr(self, name), name))
        if not np.isfinite(self.peierls_period) or self.peierls_period <= 0.0:
            raise ValueError("peierls_period must be a positive finite number.")

    def burgers_magnitude(self, lattice_constant: float) -> float:
        """Return ``|b|`` in Angstrom."""
        return float(lattice_constant) * float(np.linalg.norm(self.burgers))

    def peierls_distance(self, lattice_constant: float) -> float:
        """Return the distance between neighbouring Peierls valleys in Angstrom."""
        return float(lattice_constant) * self.peierls_period

    def peierls_offset(self, lattice_constant: float) -> np.ndarray:
        """Return the Cartesian core offset to the next Peierls valley, along x."""
        return np.array([self.peierls_distance(lattice_constant), 0.0, 0.0])


@dataclass(frozen=True)
class DislocationGeometry:
    """A straight dislocation of any character, for the monopole builder.

    Vectors are in conventional-cell lattice coordinates. The built cell has
    the glide direction along x, the slip-plane normal along y and the line
    along z (periodic).

    Args:
        burgers: Burgers vector of the full dislocation, e.g. ``(-1, 1, 1)`` for a<-111>.
        line_direction: Dislocation line direction ``xi``.
        slip_plane: Slip-plane normal.
        shift: Rigid shift of the rotated cell, as fractions of its box vectors,
            that places the core at a chosen site between atom columns.
        conventional_setting: atomman conventional setting, ``"p"`` for B2.
        partial_burgers: Burgers vector of one of two identical partials, e.g.
            ``(-0.5, 0.5, 0.5)``, if the dislocation can split. ``None`` if it cannot.
        glide_period: Distance between equivalent core sites along the glide
            direction, in units of ``a0``. Partial separations are rounded to it.
        name: Label used in output paths, e.g. ``"edge_001_110"``.
        description: Free text, e.g. the source of the geometry.
    """

    burgers: tuple[float, float, float]
    line_direction: tuple[float, float, float]
    slip_plane: tuple[float, float, float]
    shift: tuple[float, float, float] = (0.0, 0.25, 0.0)
    conventional_setting: str = "p"
    partial_burgers: tuple[float, float, float] | None = None
    glide_period: float = 1.0
    name: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        for name in ("burgers", "line_direction", "slip_plane", "shift"):
            object.__setattr__(self, name, _float_triplet(getattr(self, name), name))
        if self.partial_burgers is not None:
            object.__setattr__(self, "partial_burgers", _float_triplet(self.partial_burgers, "partial_burgers"))
        b, xi, n = (np.asarray(v) for v in (self.burgers, self.line_direction, self.slip_plane))
        if not np.any(b) or not np.any(xi) or not np.any(n):
            raise ValueError("burgers, line_direction and slip_plane must be non-zero.")
        if abs(np.dot(b, n)) > 1e-8:
            raise ValueError("The Burgers vector must lie in the slip plane.")
        if abs(np.dot(xi, n)) > 1e-8:
            raise ValueError("The line direction must lie in the slip plane.")
        if self.partial_burgers is not None:
            if not np.allclose(2.0 * np.asarray(self.partial_burgers), b):
                raise ValueError("partial_burgers must be half of burgers (two identical partials).")
        if not np.isfinite(self.glide_period) or self.glide_period <= 0.0:
            raise ValueError("glide_period must be a positive finite number.")

    @property
    def character_angle(self) -> float:
        """Angle between Burgers vector and line direction in degrees (0 screw, 90 edge)."""
        b = np.asarray(self.burgers) / np.linalg.norm(self.burgers)
        xi = np.asarray(self.line_direction) / np.linalg.norm(self.line_direction)
        return float(np.degrees(np.arccos(np.clip(abs(np.dot(b, xi)), 0.0, 1.0))))

    @property
    def character(self) -> str:
        """``"screw"``, ``"edge"`` or ``"mixed"``."""
        angle = self.character_angle
        if angle < 1e-6:
            return "screw"
        if abs(angle - 90.0) < 1e-6:
            return "edge"
        return "mixed"

    @property
    def can_dissociate(self) -> bool:
        """Whether partial Burgers vectors are defined for this dislocation."""
        return self.partial_burgers is not None

    def burgers_magnitude(self, lattice_constant: float) -> float:
        """Return ``|b|`` in Angstrom."""
        return float(lattice_constant) * float(np.linalg.norm(self.burgers))

    def glide_distance(self, lattice_constant: float) -> float:
        """Return the distance between equivalent core sites along the glide direction in Angstrom."""
        return float(lattice_constant) * self.glide_period


@dataclass(frozen=True, repr=False)
class CrystalPrototype:
    """Everything a defect benchmark needs to know about one crystal structure.

    Args:
        name: Structure name, e.g. ``"bcc"``.
        builder: ``builder(species, lattice_constant) -> Atoms`` returning the
            conventional cell.
        n_species: Number of chemical species the builder expects.
        elastic_symmetry: Symmetry passed to the elastic-constant fit, e.g. ``"cubic"``.
        interstitials: Interstitial sites keyed by name.
        defect_supercell: Repetitions of the conventional cell for point defects.
        surfaces: Surfaces for surface-energy calculations.
        phonon: Phonon band path, or ``None`` to skip the phonon step.
        stacking_faults: Slip systems for generalized stacking-fault curves, keyed by label.
        traction_surfaces: Surfaces for traction-separation curves.
        screw: Screw-dislocation geometry, or ``None`` if not supported.
        dislocations: Dislocation geometries for the monopole builder, keyed by name.
    """

    name: str
    builder: Callable[[Sequence[str], float], Atoms]
    n_species: int = 1
    elastic_symmetry: str = "cubic"
    interstitials: Mapping[str, InterstitialSite] = field(default_factory=dict)
    defect_supercell: tuple[int, int, int] = (4, 4, 4)
    surfaces: tuple[Miller, ...] = ()
    phonon: PhononPath | None = None
    stacking_faults: Mapping[str, SlipSystem] = field(default_factory=dict)
    traction_surfaces: tuple[Miller, ...] = ()
    screw: ScrewDislocationGeometry | None = None
    dislocations: Mapping[str, DislocationGeometry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "interstitials", _frozen_mapping(self.interstitials))
        object.__setattr__(self, "dislocations", _frozen_mapping(self.dislocations))
        object.__setattr__(self, "stacking_faults", _frozen_mapping(self.stacking_faults))
        object.__setattr__(self, "surfaces", tuple(as_integer_triplet(s, "surface") for s in self.surfaces))
        object.__setattr__(
            self, "traction_surfaces", tuple(as_integer_triplet(s, "surface") for s in self.traction_surfaces)
        )

    def __repr__(self) -> str:
        return f"CrystalPrototype(name={self.name!r}, n_species={self.n_species})"

    def build(self, species: Sequence[str], lattice_constant: float) -> Atoms:
        """Build the conventional cell for ``species`` at ``lattice_constant``."""
        species = tuple(species)
        if len(species) != self.n_species:
            raise ValueError(
                f"The {self.name} prototype needs {self.n_species} species, got {len(species)}: {species}."
            )
        if not np.isfinite(lattice_constant) or lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be a positive finite number.")
        return self.builder(species, float(lattice_constant))


@dataclass(frozen=True)
class Material:
    """A chemical system in a given crystal structure.

    Args:
        id: Unique id, e.g. ``"W"`` or ``"NiAl"``. Packaged reference data, if
            any, are in ``atomdefectkit/data/<id>/``.
        species: Chemical species in the order the prototype expects.
        prototype: Crystal structure.
        initial_a0: Starting lattice-constant guess in Angstrom.
        description: Free-text description.
    """

    id: str
    species: tuple[str, ...]
    prototype: CrystalPrototype
    initial_a0: float
    description: str = ""

    def __post_init__(self) -> None:
        species = (self.species,) if isinstance(self.species, str) else tuple(self.species)
        unknown = [symbol for symbol in species if symbol not in atomic_numbers]
        if unknown:
            raise ValueError(f"Unknown chemical symbol(s): {', '.join(unknown)}")
        if len(species) != self.prototype.n_species:
            raise ValueError(
                f"The {self.prototype.name} prototype needs {self.prototype.n_species} species, got {species}."
            )
        if not np.isfinite(self.initial_a0) or self.initial_a0 <= 0.0:
            raise ValueError("initial_a0 must be a positive finite number.")
        object.__setattr__(self, "species", species)

    @property
    def formula(self) -> str:
        """Return the species concatenated, e.g. ``"NiAl"``."""
        return "".join(self.species)

    @property
    def structure(self) -> str:
        """Name of the crystal prototype, e.g. ``"bcc"``."""
        return self.prototype.name

    def build(self, lattice_constant: float | None = None) -> Atoms:
        """Build the conventional cell, at ``initial_a0`` unless a lattice constant is given."""
        a0 = self.initial_a0 if lattice_constant is None else lattice_constant
        return self.prototype.build(self.species, a0)

    def interstitial_species(self, site: InterstitialSite) -> str:
        """Species placed at ``site``: its own species, else the first host species."""
        return site.species or self.species[0]


#: Registered crystal prototypes keyed by lower-case name.
PROTOTYPE_REGISTRY: dict[str, CrystalPrototype] = {}


def register_prototype(prototype: CrystalPrototype, *, overwrite: bool = False) -> CrystalPrototype:
    """Register a crystal prototype so materials can be created from its name, e.g. ``"b2"``.

    Raises:
        ValueError: If the name is already registered and ``overwrite`` is False.
    """
    key = prototype.name.lower()
    if key in PROTOTYPE_REGISTRY and not overwrite and PROTOTYPE_REGISTRY[key] is not prototype:
        raise ValueError(f"Crystal prototype {prototype.name!r} is already registered.")
    PROTOTYPE_REGISTRY[key] = prototype
    return prototype


def get_prototype(name: str) -> CrystalPrototype:
    """Return a registered crystal prototype by name (case-insensitive).

    Raises:
        KeyError: If no prototype with that name is registered.
    """
    try:
        return PROTOTYPE_REGISTRY[name.lower()]
    except KeyError:
        known = ", ".join(sorted(PROTOTYPE_REGISTRY))
        raise KeyError(f"Unknown crystal structure {name!r}. Registered structures: {known}.") from None


def available_prototypes() -> list[str]:
    """Return the names of all registered crystal prototypes."""
    return sorted(PROTOTYPE_REGISTRY)


#: Registered materials keyed by lower-case id.
MATERIAL_REGISTRY: dict[str, Material] = {}


def register_material(material: Material, *, overwrite: bool = False) -> Material:
    """Register a material so it can be looked up by id.

    Args:
        material: Material to register.
        overwrite: Replace an existing registration with the same id.

    Returns:
        Material: The registered material, so this can be used inline.

    Raises:
        ValueError: If the id is already registered and ``overwrite`` is False.
    """
    key = material.id.lower()
    if key in MATERIAL_REGISTRY and not overwrite and MATERIAL_REGISTRY[key] != material:
        raise ValueError(f"Material {material.id!r} is already registered.")
    MATERIAL_REGISTRY[key] = material
    return material


def get_material(material_id: str) -> Material:
    """Return a registered material by id (case-insensitive).

    Raises:
        KeyError: If no material with that id is registered.
    """
    try:
        return MATERIAL_REGISTRY[material_id.lower()]
    except KeyError:
        known = ", ".join(sorted(m.id for m in MATERIAL_REGISTRY.values()))
        raise KeyError(f"Unknown material {material_id!r}. Registered materials: {known}.") from None


def available_materials() -> list[str]:
    """Return the ids of all registered materials."""
    return sorted(material.id for material in MATERIAL_REGISTRY.values())
