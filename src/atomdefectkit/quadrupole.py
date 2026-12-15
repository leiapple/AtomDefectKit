"""Periodic dislocation quadrupoles for Peierls-barrier NEB in B2 crystals.

A fully periodic cell holds a dislocation dipole, ``+b`` at ``c`` and ``-b`` at
``c + d``. Two layouts are available:

``"quadrupolar"`` (default)
    The standard quadrupole (checkerboard): in-plane cell vectors
    ``U1 = (Lx, 0)`` and ``U2`` close to ``(0, H)``, and ``d = (U1 + U2) / 2``,
    so each ``-b`` sits at the centre of a cell of ``+b`` cores and the
    nearest opposite partners are at ``(+-Lx/2, +-H/2)``. Each core is a
    centre of inversion of all the others, so the image forces cancel, and
    the two cores lie on different glide planes.
``"same_plane"``
    Both cores on one glide plane, ``d = (Lx / 2, 0)``. The cores attract each
    other along the glide direction and are only held by the lattice friction,
    so large cells can drift; kept for comparison and for split (partial) cores.

The displacement field is the anisotropic (Stroh, atomman) solution summed over
periodic images. Each Stroh field has its cut along ``-x``; for ``dy != 0`` the
cuts are turned to run along ``d``, so each dipole's cut is the finite segment
from ``+b`` to ``-b``. The cell vectors absorb the plastic shift and the
conditionally convergent linear term.

Gliding both cores by one Peierls period along ``x`` leaves ``d`` and the cell
unchanged, so the initial and final cells have the same atoms and the same
cell, as required for NEB. :func:`locate_cores` finds the cores of a relaxed
structure from the disregistry across each glide plane.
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
    dipole: np.ndarray | None = None
    layout: str = "same_plane"

    def __post_init__(self):
        if self.dipole is None:
            self.dipole = np.array([self.separation, 0.0, 0.0])
        self.dipole = np.asarray(self.dipole, dtype=float)
        self._jump = None

    @property
    def core_positions(self) -> np.ndarray:
        """Unrelaxed positions of the ``+b`` and ``-b`` cores (Angstrom)."""
        return np.array([self.core, self.core + self.dipole])

    def _cut_jump(self) -> np.ndarray:
        """Displacement jump of one Stroh field across its cut (``-x`` ray)."""
        if self._jump is None:
            eps = 1e-6
            points = np.array([[-1.0, eps, 0.0], [-1.0, -eps, 0.0]])
            values = self.stroh.displacement(points)
            self._jump = values[0] - values[1]
        return self._jump

    def _total_jump(self) -> np.ndarray:
        """Jump of a whole dislocation (two partials when split)."""
        return self._cut_jump() * (2.0 if self.partial_separation > 0.0 else 1.0)

    def _turn_cut(self, relative: np.ndarray) -> np.ndarray:
        """Correction that moves a Stroh cut from ``-x`` to the direction of ``d``."""
        phi = float(np.arctan2(self.dipole[1], self.dipole[0]))
        theta = np.arctan2(relative[:, 1], relative[:, 0])
        # Points at angles in (phi, pi] cross the turned cut: subtract one jump.
        return -np.outer(theta > phi, self._cut_jump())

    @property
    def line_length(self) -> float:
        """Periodic length along the line in Angstrom."""
        return float(self.cell_vectors[2, 2])

    def _field(self, positions, core):
        """Displacements of the dipole (+b at ``core``, -b at ``core + d``) and its images."""
        u1, u2 = self.cell_vectors[0], self.cell_vectors[1]
        dipole = self.dipole
        turned = abs(dipole[1]) > 1e-9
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
                # Two b/2 partials per dislocation, at c and c + p along x, the APB
                # ribbon between them on the glide plane. Their -x cuts run along
                # the ribbon and on from c; that full-b part is turned along d.
                offset = np.array([self.partial_separation, 0.0, 0.0])
                displacement += (
                    self.stroh.displacement(plus) - self.stroh.displacement(minus)
                    + self.stroh.displacement(plus - offset) - self.stroh.displacement(minus - offset)
                )
                if turned:
                    displacement += 2.0 * (self._turn_cut(plus) - self._turn_cut(minus))
            else:
                displacement += self.stroh.displacement(plus) - self.stroh.displacement(minus)
                if turned:
                    displacement += self._turn_cut(plus) - self._turn_cut(minus)
        return displacement

    def _cell_shift(self, core):
        """Mismatch of the truncated image sum across each in-plane cell vector."""
        rng = np.random.default_rng(0)
        u1, u2 = self.cell_vectors[0], self.cell_vectors[1]
        # Sample points away from the cut and the cores.
        frac = rng.uniform(0.0, 1.0, size=(64, 2))
        samples = frac[:, :1] * u1 + frac[:, 1:] * u2
        samples[:, 2] = 0.0
        spacing = abs(u2[1]) / (2.0 if abs(self.dipole[1]) > 1e-9 else 1.0)
        distance_to_plane = np.abs(((samples[:, 1] - core[1]) + 0.5 * spacing) % spacing - 0.5 * spacing)
        samples = samples[distance_to_plane > 0.2 * spacing]
        base = self._field(samples, core)
        shifts = []
        for vector in (u1, u2):
            moved = samples + np.array([vector[0], vector[1], 0.0])
            delta = self._field(moved, core) - base
            shifts.append(delta)
        spread = max(np.ptp(delta, axis=0).max() for delta in shifts)
        return np.array([delta.mean(axis=0) for delta in shifts]), float(spread)

    def plastic_shift(self, numeric=None) -> np.ndarray:
        """Exact shift of the two in-plane cell vectors from the dipole's slip.

        Crossing the cut once changes the displacement by the jump ``J`` (= b),
        so ``U_i`` is shifted by ``J (d x U_i) / (U1 x U2)``. The overall sign
        follows the numerical image sum ``numeric`` when given.
        """
        u1, u2 = self.cell_vectors[0, :2], self.cell_vectors[1, :2]
        area = u1[0] * u2[1] - u1[1] * u2[0]
        d = self.dipole[:2]
        fractions = np.array([(d[0] * u[1] - d[1] * u[0]) / area for u in (u1, u2)])
        exact = fractions[:, None] * self._total_jump()[None, :]
        if numeric is not None and np.sum(numeric * exact) < 0:
            exact = -exact
        return exact

    def extra_atoms(self) -> int:
        """Atoms in the material the inclined cut adds: ``|J x d| L / Omega``."""
        jump = self._total_jump()
        d = self.dipole
        area = abs(jump[0] * d[1] - jump[1] * d[0])
        volume_per_atom = self.bulk.get_volume() / len(self.bulk)
        return round(area * self.line_length / volume_per_atom)

    def _band_mask(self, reference: np.ndarray, core: np.ndarray, side: float) -> np.ndarray:
        """Atoms whose bulk positions lie in the band ``c + s d + t side J``, 0 <= s, t < 1."""
        jump = self._total_jump()[:2]
        basis = np.column_stack([self.dipole[:2], side * jump])
        if abs(np.linalg.det(basis)) < 1e-9:
            return np.zeros(len(reference), dtype=bool)
        u1, u2 = self.cell_vectors[0, :2], self.cell_vectors[1, :2]
        centre = core[:2] + 0.5 * self.dipole[:2] + 0.5 * side * jump
        relative = reference[:, :2] - centre
        # Nearest periodic image of each atom to the band centre.
        frac = np.linalg.solve(np.column_stack([u1, u2]), relative.T).T
        relative = relative - np.round(frac) @ np.array([u1, u2])
        coefficients = np.linalg.solve(basis, (relative + 0.5 * self.dipole[:2] + 0.5 * side * jump).T).T
        return np.all((coefficients >= 0.0) & (coefficients < 1.0), axis=1)

    def _remove_cut_band(self, atoms: Atoms, core: np.ndarray) -> list[str]:
        """Remove the extra material of an inclined cut: the band of atoms one ``b`` wide along it.

        The band on the side of the cut where atoms overlap is chosen (fewest
        close pairs afterwards). Screw dipoles have no extra material.
        """
        from ase.neighborlist import neighbor_list

        jump = self._total_jump()
        if abs(jump[0] * self.dipole[1] - jump[1] * self.dipole[0]) < 1e-9:
            return []
        cutoff = 0.6 * _nearest_neighbour_distance(self.bulk)
        reference = atoms.arrays["reference_positions"]
        best = None
        # Atoms can sit exactly on a band edge; try a few band offsets too.
        for side, shift in [(sd, sh) for sd in (1.0, -1.0) for sh in (0.0, 0.1, 0.25, -0.1, -0.25, -0.5)]:
            mask = self._band_mask(reference, core - shift * np.append(jump[:2], 0.0), side)
            trial = atoms[~mask]
            close = len(neighbor_list("i", trial, cutoff))
            if best is None or close < best[0]:
                best = (close, mask)
        mask = best[1]
        removed = [atoms[i].symbol for i in np.where(mask)[0]]
        del atoms[np.where(mask)[0].tolist()]
        return removed

    def configuration(self, glide_offset: float = 0.0, prune: bool = True) -> Atoms:
        """Return the quadrupole with both cores moved by ``glide_offset`` Angstrom along x.

        The cell absorbs the plastic shift of the cut; it is the same for every
        offset. In the quadrupolar layout an edge dipole has extra material
        along its inclined cut; with ``prune`` the band of atoms one ``b``
        wide along the cut is removed. Bulk positions are kept in
        ``atoms.arrays["reference_positions"]`` for :func:`locate_cores`.
        Use :func:`translated_endpoint` to make an NEB end point.
        """
        core = self.core + np.array([glide_offset, 0.0, 0.0])
        numeric, spread = self._cell_shift(self.core)
        exact = self.plastic_shift(numeric)
        # The truncated image sum adds a spurious homogeneous strain on top of
        # the plastic shift: remove it from the field so that the atoms match
        # across the cell boundary with the exact shift.
        in_plane = self.cell_vectors[:2, :2]
        gradient = np.linalg.solve(in_plane, numeric - exact)  # rows: d(u)/d(x), d(u)/d(y)
        atoms = self.bulk.copy()
        positions = atoms.get_positions()
        atoms.set_array("reference_positions", positions.copy())
        field = self._field(positions, core) - (positions[:, :2] - self.core[:2]) @ gradient
        atoms.set_positions(positions + field)
        cell = self.cell_vectors.copy()
        cell[0] += exact[0]
        cell[1] += exact[1]
        atoms.set_cell(cell, scale_atoms=False)
        atoms.wrap()
        removed = self._remove_cut_band(atoms, core) if prune else []
        atoms.info.update(
            {
                "dislocation": self.geometry.name,
                "layout": self.layout,
                "core_positions": [core.tolist(), (core + self.dipole).tolist()],
                "glide_offset_A": float(glide_offset),
                "image_sum_spread_A": spread,
                "spurious_shift_A": float(np.abs(numeric - exact).max()),
                "removed_atoms": removed,
            }
        )
        return atoms

    def glide_translation(self) -> np.ndarray:
        """Lattice translation (Angstrom, dislocation frame) that moves a core by one Peierls period."""
        x, y, z = self.geometry.rotation()
        vectors = _lattice_vectors(6)
        along = vectors @ x
        mask = np.isclose(vectors @ y, 0.0) & np.isclose(along, self.glide_distance / self.lattice_constant)
        candidates = vectors[mask]
        best = candidates[np.argmin(np.abs(candidates @ z))]
        return np.array([best @ x, 0.0, best @ z]) * self.lattice_constant


def _nearest_neighbour_distance(atoms: Atoms) -> float:
    from ase.neighborlist import neighbor_list

    distances = neighbor_list("d", atoms, 4.0)
    return float(distances.min())


def _prune_overlaps(atoms: Atoms, cutoff: float, limit: int | None = None) -> list[str]:
    """Remove atoms closer than ``cutoff`` to another; return the removed symbols.

    At most ``limit`` atoms go (the extra material of the cut); the most
    crowded atom goes first. When that would remove more of one
    species than of another, its closest overlapping partner of the
    under-removed species goes instead, so the composition stays as close to
    the bulk one as the overlaps allow.
    """
    from ase.neighborlist import neighbor_list

    removed: list[str] = []
    species = sorted(set(atoms.get_chemical_symbols()))
    while limit is None or len(removed) < limit:
        first, second, distance = neighbor_list("ijd", atoms, cutoff)
        if len(first) == 0:
            return removed
        crowded = int(np.argmax(np.bincount(first, minlength=len(atoms))))
        symbol = atoms[crowded].symbol
        counts = {name: removed.count(name) for name in species}
        if counts[symbol] > min(counts.values()):
            partners = [
                (d, j) for i, j, d in zip(first, second, distance, strict=True)
                if i == crowded and atoms[j].symbol != symbol and counts[atoms[j].symbol] == min(counts.values())
            ]
            if partners:
                crowded = int(min(partners)[1])
        removed.append(atoms[crowded].symbol)
        del atoms[crowded]
    return removed


def translated_endpoint(atoms: Atoms, translation, max_distance: float | None = None) -> Atoms:
    """Return ``atoms`` translated by a lattice vector, with atoms relabelled for NEB.

    Translating the whole periodic structure by a lattice translation that is
    one Peierls period along the glide direction gives the same structure with
    every core one period further. Each atom of the result takes the position
    of the translated atom of the same species nearest to its own position
    (a minimum-distance one-to-one matching), so far from the cores atoms do
    not move and near the cores they move by a fraction of ``b``. The energy
    of the result equals that of ``atoms``.

    Args:
        atoms: Relaxed start point.
        translation: Translation vector in Angstrom.
        max_distance: Largest allowed matching distance; defaults to 1.5
            times the translation length.

    Returns:
        ase.Atoms: End point with the same atoms, order and cell.
    """
    from scipy.optimize import linear_sum_assignment

    translation = np.asarray(translation, dtype=float)
    limit = 1.5 * float(np.linalg.norm(translation)) if max_distance is None else float(max_distance)
    moved = atoms.copy()
    moved.positions = moved.positions + translation
    moved.wrap()
    combined = atoms.copy() + moved
    combined.calc = None
    from ase.neighborlist import neighbor_list

    n = len(atoms)
    i, j, d = neighbor_list("ijd", combined, limit)
    keep = (i < n) & (j >= n)
    i, j, d = i[keep], j[keep] - n, d[keep]
    numbers = atoms.numbers
    same = numbers[i] == numbers[j]
    i, j, d = i[same], j[same], d[same]
    nearest = np.full(n, -1)
    best = np.full(n, np.inf)
    for a, b, dist in zip(i, j, d, strict=True):
        if dist < best[a]:
            best[a], nearest[a] = dist, b
    order = nearest.copy()
    taken = np.bincount(nearest[nearest >= 0], minlength=n)
    conflicted = np.where((nearest < 0) | (taken[np.maximum(nearest, 0)] != 1))[0]
    if conflicted.size:
        # Resolve clashes with an optimal assignment among the clashing atoms.
        free_targets = np.setdiff1d(np.arange(n), order[np.setdiff1d(np.arange(n), conflicted)])
        pair_cost = {(a, b): dist for a, b, dist in zip(i, j, d, strict=True)}
        cost = np.full((conflicted.size, free_targets.size), 1e6)
        for row, a in enumerate(conflicted):
            for col, b in enumerate(free_targets):
                cost[row, col] = pair_cost.get((a, b), 1e6)
        rows, cols = linear_sum_assignment(cost)
        if np.any(cost[rows, cols] >= 1e6):
            raise RuntimeError("Could not match the translated atoms; increase max_distance.")
        order[conflicted[rows]] = free_targets[cols]
    result = atoms.copy()
    target = moved.positions[order]
    # Keep each atom in the periodic image nearest to its start position.
    from ase.geometry import find_mic

    delta, _ = find_mic(target - atoms.positions, atoms.cell, pbc=True)
    result.positions = atoms.positions + delta
    if "reference_positions" in atoms.arrays:
        result.set_array("reference_positions", atoms.arrays["reference_positions"].copy())
    result.info["glide_translation_A"] = translation.tolist()
    return result


def _core_from_profile(x_rel, disregistry, b_length, start) -> dict:
    """Core position from a disregistry profile.

    Pairs whose disregistry (mod b) is near b/2 are weighted by a Gaussian in
    the distance from b/2; the core is their weighted mean x within a quarter
    cell of the unrelaxed site. The width is the x range of pairs within b/4.
    """
    phase = np.mod(disregistry, b_length)
    offset = np.abs(phase - 0.5 * b_length)
    window = np.abs(x_rel) < 0.25 * (np.ptp(x_rel) + 1e-9)
    weight = np.exp(-((offset / (0.25 * b_length)) ** 2)) * window
    if weight.sum() < 1e-6:
        return {"x_A": float("nan"), "width_A": float("nan"), "n_pairs": len(x_rel)}
    x_core = float(np.sum(weight * x_rel) / weight.sum())
    inside = window & (offset < 0.25 * b_length)
    width = float(np.ptp(x_rel[inside])) if inside.any() else 0.0
    return {"x_A": float(start + x_core), "width_A": width, "n_pairs": len(x_rel)}


def locate_cores(atoms: Atoms, quadrupole: Quadrupole) -> list[dict]:
    """Find each core of a (relaxed) quadrupole structure from the slip disregistry.

    For the glide plane of each core, atoms just above and just below the
    plane are paired by their bulk positions, and the disregistry
    ``(u_above - u_below) . b`` is taken modulo ``|b|``. The core is where it
    passes ``|b| / 2``: the mean x of the pairs near that value, weighted by
    how close they are, within a quarter cell of the unrelaxed site. The
    width is the x range of pairs within ``|b| / 4`` of ``|b| / 2``, which
    grows when the core spreads or splits. Unrelaxed (Volterra) cores are
    narrower than an atomic spacing, so expect about half a spacing of error
    there; use it to follow core motion between relaxed structures.

    Args:
        atoms: Structure from :meth:`Quadrupole.configuration`, relaxed or not;
            it needs ``arrays["reference_positions"]``.
        quadrupole: The quadrupole it was built from.

    Returns:
        list[dict]: For the ``+b`` and ``-b`` cores, ``x_A`` (core position
        along x), ``width_A`` and ``n_pairs``.
    """
    from ase.geometry import find_mic
    from scipy.spatial import cKDTree

    reference = atoms.arrays["reference_positions"]
    displacement, _ = find_mic(atoms.positions - reference, atoms.cell, pbc=True)
    burgers = np.asarray(quadrupole.stroh.burgers, dtype=float)
    b_length = float(np.linalg.norm(burgers))
    direction = burgers / b_length
    length_x = float(quadrupole.cell_vectors[0, 0])
    length_z = float(quadrupole.cell_vectors[2, 2])
    height = float(quadrupole.cell_vectors[1, 1])
    planes = np.unique(np.round(np.mod(reference[:, 1], height), 3))
    results = []
    for core in quadrupole.core_positions:
        plane_y = float(np.mod(core[1], height))
        above_y = planes[planes > plane_y].min(initial=planes.min() + height)
        below_y = planes[planes < plane_y].max(initial=planes.max() - height)
        ref_y = np.mod(reference[:, 1], height)
        above = np.where(np.isclose(ref_y, np.mod(above_y, height), atol=1e-2))[0]
        below = np.where(np.isclose(ref_y, np.mod(below_y, height), atol=1e-2))[0]
        # Compare above/below in the frame where the plane is straight: x minus the U2 tilt.
        tilt = quadrupole.cell_vectors[1, 0] / height

        def flat(index, y, tilt=tilt):
            xz = np.column_stack(
                [np.mod(reference[index, 0] - tilt * (reference[index, 1] - y), length_x),
                 np.mod(reference[index, 2], length_z)]
            )
            return xz

        upper = flat(above, plane_y)
        lower = flat(below, plane_y)
        tree = cKDTree(np.mod(lower, [length_x, length_z]), boxsize=[length_x, length_z])
        _, nearest = tree.query(np.mod(upper, [length_x, length_z]))
        disregistry = (displacement[above] - displacement[below[nearest]]) @ direction
        start = float(np.mod(core[0] - tilt * (core[1] - plane_y), length_x))
        x_rel = np.mod(upper[:, 0] - start + 0.5 * length_x, length_x) - 0.5 * length_x
        results.append(_core_from_profile(x_rel, disregistry, b_length, start))
    return results


def _overlapping_dipole(bulk, geometry, a0, cij, cell_vectors, core, dipole, n_images):
    from ase.neighborlist import neighbor_list

    rotation = geometry.rotation()
    if np.isclose(np.asarray(geometry.burgers, dtype=float) @ rotation[0], 0.0):
        return dipole
    cutoff = 0.6 * _nearest_neighbour_distance(bulk)
    counts = []
    for sign in (1.0, -1.0):
        trial = Quadrupole(
            geometry=geometry, lattice_constant=a0, bulk=bulk, cell_vectors=cell_vectors, core=core,
            separation=0.0, glide_distance=0.0, stroh=_stroh(geometry, a0, cij), n_images=n_images,
            dipole=sign * dipole, layout="quadrupolar",
        )
        counts.append(len(neighbor_list("i", trial.configuration(0.0, prune=False), cutoff)))
    return dipole if counts[0] >= counts[1] else -dipole


def build_quadrupole_cell(
    bulk: Atoms,
    geometry: QuadrupoleGeometry,
    cij,
    *,
    n_glide: int = 6,
    line_repeats: int = 1,
    height_ratio: float | None = None,
    n_images: int = 8,
    partial_separation: float = 0.0,
    layout: str = "quadrupolar",
) -> Quadrupole:
    """Build the oriented periodic cell of a dislocation quadrupole.

    Args:
        bulk: Conventional cubic cell (two-atom B2 cell) at the lattice constant.
        geometry: Dislocation orientation and core site.
        cij: 6x6 elastic constants in GPa (Voigt, cubic frame).
        n_glide: Half the cell length ``Lx`` in glide periods, rounded up to
            whole lattice periods along x. For ``"same_plane"`` this is the
            dipole separation.
        line_repeats: Lattice periods along the line.
        height_ratio: Cell height over ``Lx``. Defaults to 1.0 for
            ``"quadrupolar"`` (square cell, nearest opposite partners at 45
            degrees) and to 0.25 for ``"same_plane"`` (the out-of-plane image
            offset ``h = d / 2``).
        n_images: Periodic images summed in each in-plane direction.
        partial_separation: If positive, split each dislocation into two b/2
            partials this far apart (Angstrom, rounded to whole Peierls
            periods), bounding an APB ribbon on the glide plane; for the
            a<111> dislocations.
        layout: ``"quadrupolar"`` (cores on different glide planes, image
            forces cancel by symmetry) or ``"same_plane"``.

    Returns:
        Quadrupole: Use :meth:`Quadrupole.configuration` to get atoms.
    """
    if layout not in ("quadrupolar", "same_plane"):
        raise ValueError("layout must be 'quadrupolar' or 'same_plane'.")
    if height_ratio is None:
        height_ratio = 1.0 if layout == "quadrupolar" else 0.25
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
    length = 2.0 * separation
    if layout == "same_plane":
        height = max(1, round(2.0 * height_ratio * separation / y_step)) * y_step
        u2_int = _choose_second_vector(rotation, (separation - height) / a0, height / a0)
        dipole = np.array([separation, 0.0, 0.0])
    else:
        # U2 = 2 v with v a lattice vector near (0, H / 2), so d = (U1 + U2) / 2
        # = U1 / 2 + v is a lattice vector: the -b core site is equivalent.
        half_height = max(1, round(0.5 * height_ratio * length / y_step)) * y_step
        v_int = _choose_second_vector(rotation, 0.0, half_height / a0)
        u2_int = 2 * v_int
        dipole = None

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
    if dipole is None:
        dipole = 0.5 * (cell_vectors[0] + cell_vectors[1])
        dipole[2] = 0.0
        # -d and +d give the same dislocations (2d is a cell vector) but cuts
        # in opposite directions. For an edge component the inclined cut
        # either overlaps atoms (removed by pruning) or opens a gap; keep the
        # sign that overlaps. With no edge component both are equivalent.
        dipole = _overlapping_dipole(lab, geometry, a0, cij, cell_vectors, core, dipole, n_images)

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
        dipole=dipole,
        layout=layout,
    )


__all__ = [
    "B2_QUADRUPOLE_GEOMETRIES",
    "Quadrupole",
    "QuadrupoleGeometry",
    "build_quadrupole_cell",
    "glide_period",
    "locate_cores",
    "translated_endpoint",
]
