"""Periodic dislocation quadrupoles for Peierls-barrier NEB in B2 crystals.

A fully periodic cell holds a dislocation dipole: ``+b`` at ``c`` and ``-b`` at
``c + (d, 0, 0)``, on the same glide plane, so the Volterra cut is a finite
segment in the glide plane. The second cell vector is chosen so that the
nearest ``-b`` images of each ``+b`` core sit at about 45 degrees, at
``(h, -h)`` and ``(-h, h)``, which is the stable arrangement for an edge
dipole; the same-plane partners are farther away (``d > sqrt(2) h``). The
displacement field is the anisotropic (Stroh, atomman) solution summed over
periodic images, and the cell vectors absorb the plastic shift and the
conditionally convergent linear term.

Gliding both cores by one Peierls period ``g`` changes only a thin band of the
cut on each glide plane, so the initial and final cells have the same atoms and
the same cell, as required for NEB.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.build import make_supercell


@dataclass(frozen=True)
class QuadrupoleGeometry:
    """Orientation and core site of one dislocation type in a cubic crystal.

    Args:
        name: Identifier, e.g. ``"edge_001_110"``.
        axes: Rows ``x`` (glide direction), ``y`` (slip-plane normal) and ``z``
            (line direction), as integer cubic directions; right-handed.
        burgers: Burgers vector in units of the lattice constant, cubic frame.
        core: Core position in the oriented frame, in units of the lattice
            constant, relative to an atom of the first sublattice.
        description: Free text.
    """

    name: str
    axes: tuple
    burgers: tuple
    core: tuple
    description: str = ""

    def rotation(self) -> np.ndarray:
        """Rows are the unit vectors x, y, z in the cubic frame."""
        axes = np.asarray(self.axes, dtype=float)
        return axes / np.linalg.norm(axes, axis=1)[:, None]

    @property
    def character(self) -> str:
        """``"screw"`` if b is parallel to the line, ``"edge"`` if perpendicular, else ``"mixed"``."""
        b = np.asarray(self.burgers, dtype=float)
        z = self.rotation()[2]
        cosine = abs(b @ z) / np.linalg.norm(b)
        if np.isclose(cosine, 1.0):
            return "screw"
        if np.isclose(cosine, 0.0):
            return "edge"
        return "mixed"


_SOURCE = "Orientation of La Rosa et al., Acta Mater. 301 (2025) 121561, Fig. 3."

#: The four (110) dislocations of La Rosa et al. (2025). Core sites lie midway
#: between (110) planes: for the screws at the centre of a square ([001]) or
#: triangle ([-111]) of atomic columns.
B2_QUADRUPOLE_GEOMETRIES = {
    "edge_001_110": QuadrupoleGeometry(
        "edge_001_110", ((0, 0, 1), (1, 1, 0), (-1, 1, 0)), (0, 0, 1),
        (0.5, np.sqrt(2.0) / 4.0, 0.0), f"Edge (110)[001], line [-110]. {_SOURCE}",
    ),
    "screw_001_110": QuadrupoleGeometry(
        "screw_001_110", ((1, -1, 0), (1, 1, 0), (0, 0, 1)), (0, 0, 1),
        (np.sqrt(2.0) / 4.0, np.sqrt(2.0) / 4.0, 0.0), f"Screw (110)[001], line [001]. {_SOURCE}",
    ),
    "edge_-111_110": QuadrupoleGeometry(
        "edge_-111_110", ((-1, 1, 1), (1, 1, 0), (-1, 1, -2)), (-1, 1, 1),
        (np.sqrt(3.0) / 6.0, np.sqrt(2.0) / 4.0, 0.0), f"Edge (110)[-111], line [-11-2]. {_SOURCE}",
    ),
    "screw_-111_110": QuadrupoleGeometry(
        "screw_-111_110", ((-1, 1, -2), (-1, -1, 0), (-1, 1, 1)), (-1, 1, 1),
        (np.sqrt(6.0) / 6.0, np.sqrt(2.0) / 6.0, 0.0), f"Screw (110)[-111], line [-111]. {_SOURCE}",
    ),
}


def _lattice_vectors(max_index: int) -> np.ndarray:
    """Translations of the ordered B2 lattice: integer cubic vectors (lattice units)."""
    span = range(-max_index, max_index + 1)
    return np.array(list(itertools.product(span, span, span)), dtype=float)


def glide_period(geometry: QuadrupoleGeometry, max_index: int = 6) -> float:
    """Shortest translation along the glide direction, in lattice units.

    A translation of the simple-cubic (B2) lattice that has no component
    along the plane normal maps a core site onto an equivalent one; its
    component along the line is irrelevant for a periodic line.
    """
    x, y, _ = geometry.rotation()
    vectors = _lattice_vectors(max_index)
    along = vectors @ x
    in_plane = np.isclose(vectors @ y, 0.0)
    candidates = along[in_plane & (along > 1e-9)]
    return float(candidates.min())


def _period_along(direction: np.ndarray) -> np.ndarray:
    """Shortest integer vector parallel to ``direction``."""
    direction = np.asarray(direction, dtype=int)
    divisor = np.gcd.reduce(np.abs(direction[direction != 0]))
    return direction // divisor


def _choose_second_vector(rotation, target_x, target_y, max_index=12):
    """Integer cubic vector with y-component ``target_y`` and x-component closest to ``target_x``."""
    x, y, _ = rotation
    span = range(-max_index, max_index + 1)
    best = None
    for t in itertools.product(span, span, span):
        t = np.array(t, dtype=float)
        ty = t @ y
        if not np.isclose(ty, target_y, atol=1e-6):
            continue
        score = abs(t @ x - target_x) + 1e-3 * abs(t @ rotation[2])
        if best is None or score < best[0]:
            best = (score, t)
    if best is None:
        raise ValueError("No lattice vector with the requested normal component; increase max_index.")
    return best[1].astype(int)


def _stroh(geometry: QuadrupoleGeometry, lattice_constant: float, cij, fraction: float = 1.0):
    import atomman

    constants = atomman.ElasticConstants(Cij=np.asarray(cij, dtype=float))
    burgers = fraction * np.asarray(geometry.burgers, dtype=float) * lattice_constant
    return atomman.defect.Stroh(constants, burgers=burgers, axes=np.asarray(geometry.axes))


@dataclass
class Quadrupole:
    """Bulk reference and geometry of a periodic dislocation quadrupole.

    Build it with :func:`build_quadrupole_cell`, then call :meth:`configuration`
    for any glide offset.
    """

    geometry: QuadrupoleGeometry
    lattice_constant: float
    bulk: Atoms
    cell_vectors: np.ndarray
    core: np.ndarray
    separation: float
    glide_distance: float
    stroh: object
    n_images: int
    partial_separation: float = 0.0

    @property
    def line_length(self) -> float:
        """Periodic length along the line in Angstrom."""
        return float(self.cell_vectors[2, 2])

    def _field(self, positions, core):
        """Displacements of the dipole (+b at ``core``, -b at ``core + d``) and its images."""
        u1, u2 = self.cell_vectors[0], self.cell_vectors[1]
        dipole = np.array([self.separation, 0.0, 0.0])
        displacement = np.zeros_like(positions)
        span = range(-self.n_images, self.n_images + 1)
        for n1, n2 in itertools.product(span, span):
            shift = n1 * u1 + n2 * u2
            shift[2] = 0.0
            plus = positions - core - shift
            minus = plus - dipole
            plus[:, 2] = 0.0
            minus[:, 2] = 0.0
            if self.partial_separation > 0.0:
                # Two b/2 partials per dislocation, the APB ribbon between them.
                offset = np.array([self.partial_separation, 0.0, 0.0])
                displacement += (
                    self.stroh.displacement(plus) - self.stroh.displacement(minus)
                    + self.stroh.displacement(plus - offset) - self.stroh.displacement(minus - offset)
                )
            else:
                displacement += self.stroh.displacement(plus) - self.stroh.displacement(minus)
        return displacement

    def _cell_shift(self, core):
        """Mismatch of the truncated image sum across each in-plane cell vector."""
        rng = np.random.default_rng(0)
        u1, u2 = self.cell_vectors[0], self.cell_vectors[1]
        # Sample points away from the cut and the cores.
        frac = rng.uniform(0.0, 1.0, size=(64, 2))
        samples = frac[:, :1] * u1 + frac[:, 1:] * u2
        samples[:, 2] = 0.0
        distance_to_plane = np.abs(((samples[:, 1] - core[1]) + 0.5 * u2[1]) % u2[1] - 0.5 * u2[1])
        samples = samples[distance_to_plane > 0.2 * abs(u2[1])]
        base = self._field(samples, core)
        shifts = []
        for vector in (u1, u2):
            moved = samples + np.array([vector[0], vector[1], 0.0])
            delta = self._field(moved, core) - base
            shifts.append(delta)
        spread = max(np.ptp(delta, axis=0).max() for delta in shifts)
        return np.array([delta.mean(axis=0) for delta in shifts]), float(spread)

    def configuration(self, glide_offset: float = 0.0) -> Atoms:
        """Return the quadrupole with both cores moved by ``glide_offset`` Angstrom along x.

        The cell absorbs the plastic shift of the cut; it is the same for every
        offset, so configurations with different offsets can be NEB endpoints.
        """
        core = self.core + np.array([glide_offset, 0.0, 0.0])
        shifts, spread = self._cell_shift(self.core)
        atoms = self.bulk.copy()
        positions = atoms.get_positions()
        atoms.set_positions(positions + self._field(positions, core))
        cell = self.cell_vectors.copy()
        cell[0] += shifts[0]
        cell[1] += shifts[1]
        atoms.set_cell(cell, scale_atoms=False)
        atoms.wrap()
        atoms.info.update(
            {
                "dislocation": self.geometry.name,
                "core_positions": [core.tolist(), (core + np.array([self.separation, 0.0, 0.0])).tolist()],
                "glide_offset_A": float(glide_offset),
                "image_sum_spread_A": spread,
            }
        )
        return atoms


def build_quadrupole_cell(
    bulk: Atoms,
    geometry: QuadrupoleGeometry,
    cij,
    *,
    n_glide: int = 6,
    line_repeats: int = 1,
    height_ratio: float = 0.5,
    n_images: int = 8,
    partial_separation: float = 0.0,
) -> Quadrupole:
    """Build the oriented periodic cell of a dislocation quadrupole.

    Args:
        bulk: Conventional cubic cell (two-atom B2 cell) at the lattice constant.
        geometry: Dislocation orientation and core site.
        cij: 6x6 elastic constants in GPa (Voigt, cubic frame).
        n_glide: Minimum dipole separation ``d`` in glide periods; ``d`` is
            rounded up to half a whole number of lattice periods along x.
        line_repeats: Lattice periods along the line.
        height_ratio: Target ``h / d`` for the out-of-plane image offset.
        n_images: Periodic images summed in each in-plane direction.
        partial_separation: If positive, split each dislocation into two b/2
            partials this far apart (Angstrom, rounded to whole Peierls
            periods), bounding an APB ribbon; for the a<111> dislocations.

    Returns:
        Quadrupole: Use :meth:`Quadrupole.configuration` to get atoms.
    """
    a0 = float(bulk.cell[0, 0])
    rotation = geometry.rotation()
    x_axis, _, z_axis = (np.asarray(v, dtype=int) for v in geometry.axes)
    if not np.allclose(np.cross(rotation[0], rotation[1]), rotation[2]):
        raise ValueError("axes must be right-handed: x cross y = z.")
    glide = glide_period(geometry) * a0

    x_period_vector = _period_along(x_axis)
    x_period = np.linalg.norm(x_period_vector) * a0
    # U1 = 2 d along x; d must be a whole number of x periods (lattice translation).
    half_repeats = max(1, int(np.ceil(n_glide * glide / x_period)))
    separation = half_repeats * x_period
    u1_int = 2 * half_repeats * x_period_vector

    # Normal spacing of lattice planes containing translations: y components of lattice vectors.
    y_step = min(
        abs(t @ rotation[1]) for t in _lattice_vectors(4) if abs(t @ rotation[1]) > 1e-9
    ) * a0
    height = max(1, round(height_ratio * separation / y_step)) * y_step
    u2_int = _choose_second_vector(rotation, (separation - height) / a0, height / a0)

    z_period_vector = _period_along(z_axis)
    u3_int = line_repeats * z_period_vector

    matrix = np.array([u1_int, u2_int, u3_int])
    if np.linalg.det(matrix) < 0:
        raise ValueError("Quadrupole cell vectors are left-handed.")
    supercell = make_supercell(bulk, matrix, wrap=True)
    # Rotate from the cubic frame into the dislocation frame.
    lab = supercell.copy()
    lab.set_cell(supercell.cell.array @ rotation.T, scale_atoms=True)
    lab.wrap()
    cell_vectors = np.array(lab.cell)
    if not np.allclose(cell_vectors[0, 1:], 0.0) or not np.allclose(cell_vectors[2, :2], 0.0):
        raise RuntimeError("Unexpected cell orientation.")

    # The core may sit anywhere in the periodic cell; keep it on its site.
    core = np.asarray(geometry.core, dtype=float) * a0

    return Quadrupole(
        geometry=geometry,
        lattice_constant=a0,
        bulk=lab,
        cell_vectors=cell_vectors,
        core=core,
        separation=float(separation),
        glide_distance=float(glide),
        stroh=_stroh(geometry, a0, cij, 0.5 if partial_separation > 0.0 else 1.0),
        n_images=n_images,
        partial_separation=float(np.round(partial_separation / glide) * glide) if partial_separation > 0 else 0.0,
    )


__all__ = [
    "B2_QUADRUPOLE_GEOMETRIES",
    "Quadrupole",
    "QuadrupoleGeometry",
    "build_quadrupole_cell",
    "glide_period",
]
