"""Anisotropic linear-elastic fracture criteria.

The public interface uses elastic constants in GPa, fracture energies in
J/m^2, angles in radians, and returns stress-intensity factors in MPa sqrt(m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.constraints import FixAtoms
from matscipy.elasticity import rotate_elastic_constants
from matscipy.fracture_mechanics.crack import CubicCrystalCrack
from matscipy.fracture_mechanics import clusters


_SIF_CONVERSION = np.sqrt(1.0e-3)
_MPA_SQRT_M_TO_GPA_SQRT_ANGSTROM = 100.0
_LATTICE_BUILDERS = {
    "bcc": clusters.bcc,
    "diamond": clusters.diamond,
    "fcc": clusters.fcc,
    "sc": clusters.sc,
}


def _unit_vector(vector, name: str) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"{name} must contain exactly three components")
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return vector / norm


@dataclass(frozen=True)
class RiceCriterionResult:
    """Intermediate quantities accompanying a Rice-criterion prediction."""

    critical_stress_intensity: float
    elastic_coefficient: float
    resolved_shear_factor: float


class FractureSimulation:
    """Evaluate Griffith cleavage and Rice emission for an anisotropic solid.

    The local crack axes are ``x`` along crack propagation, ``y`` normal to
    the crack plane, and ``z`` along the crack front. ``elastic_constants``
    uses engineering-strain Voigt order ``(xx, yy, zz, yz, xz, xy)``.

    Parameters
    ----------
    elastic_constants
        Symmetric 6x6 stiffness matrix in GPa, expressed in crystal axes.
    crack_plane_normal
        Crack-plane normal in crystal coordinates.
    crack_front
        Crack-front direction in crystal coordinates.
    """

    def __init__(
        self,
        elastic_constants,
        crack_plane_normal,
        crack_front,
    ) -> None:
        stiffness = np.asarray(elastic_constants, dtype=float)
        if stiffness.shape != (6, 6):
            raise ValueError("elastic_constants must be a 6x6 matrix")
        if not np.all(np.isfinite(stiffness)):
            raise ValueError("elastic_constants must contain only finite values")
        if not np.allclose(stiffness, stiffness.T, rtol=1e-8, atol=1e-10):
            raise ValueError("elastic_constants must be symmetric")
        if np.min(np.linalg.eigvalsh(stiffness)) <= 0.0:
            raise ValueError("elastic_constants must be positive definite")

        crack_plane_normal = np.asarray(crack_plane_normal, dtype=float)
        crack_front = np.asarray(crack_front, dtype=float)
        normal = _unit_vector(crack_plane_normal, "crack_plane_normal")
        front = _unit_vector(crack_front, "crack_front")
        if not np.isclose(np.dot(normal, front), 0.0, atol=1e-8):
            raise ValueError("crack_plane_normal and crack_front must be perpendicular")

        propagation = np.cross(normal, front)
        propagation /= np.linalg.norm(propagation)
        rotation = np.vstack((propagation, normal, front))

        self.elastic_constants = stiffness.copy()
        self.crack_plane_normal_crystal = crack_plane_normal.copy()
        self.crack_front_crystal = crack_front.copy()
        self.crack_plane_normal = normal
        self.crack_front = front
        self.crack_propagation_direction = propagation
        self.rotation_matrix = rotation
        self.rotated_elastic_constants = rotate_elastic_constants(stiffness, rotation)

        # Let matscipy construct the anisotropic crack solution. Crot avoids a
        # second rotation because the stiffness is already in local crack axes.
        self._matscipy_crack = CubicCrystalCrack(
            crack_surface=(0.0, 1.0, 0.0),
            crack_front=(0.0, 0.0, 1.0),
            Crot=self.rotated_elastic_constants,
        )

    def make_crack_sample(
        self,
        element: str,
        lattice_constant: float,
        size,
        *,
        lattice: str = "bcc",
        boundary_width=(1.0, 1.0),
        vacuum: float = 0.0,
        shift=None,
        fix_boundary: bool = True,
    ):
        """Build an oriented atomistic crack cluster with matscipy.

        The sample axes follow the continuum solution: ``x`` is crack
        propagation, ``y`` is the crack-plane normal, and ``z`` is the
        periodic crack front. Boundary atoms receive matscipy's ``groups == 0``
        label and, by default, an ASE ``FixAtoms`` constraint for subsequent
        relaxation.

        Parameters
        ----------
        element
            Chemical symbol passed to the ASE lattice constructor.
        lattice_constant
            Cubic lattice constant in Angstrom.
        size
            Three positive repeat counts ``(nx, ny, nz)``.
        lattice
            One of ``"bcc"``, ``"fcc"``, ``"diamond"``, or ``"sc"``.
        boundary_width
            Width of the fixed x and y skins in oriented unit-cell counts.
            Pass ``None`` to omit matscipy's group labels.
        vacuum
            Vacuum padding in Angstrom along non-periodic x and y directions.
        shift
            Optional fractional unit-cell shift passed to matscipy.
        fix_boundary
            Apply ``FixAtoms`` to atoms with ``groups == 0``.
        """
        if lattice not in _LATTICE_BUILDERS:
            choices = ", ".join(sorted(_LATTICE_BUILDERS))
            raise ValueError(f"lattice must be one of: {choices}")
        if not np.isfinite(lattice_constant) or lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be finite and positive")

        size_array = np.asarray(size)
        if (
            size_array.shape != (3,)
            or not np.issubdtype(size_array.dtype, np.integer)
            or np.any(size_array <= 0)
        ):
            raise ValueError("size must contain three positive integers")
        size_tuple = tuple(int(value) for value in size_array)

        plane_indices = np.rint(self.crack_plane_normal_crystal).astype(int)
        front_indices = np.rint(self.crack_front_crystal).astype(int)
        if not np.allclose(plane_indices, self.crack_plane_normal_crystal) or not np.allclose(
            front_indices, self.crack_front_crystal
        ):
            raise ValueError(
                "make_crack_sample requires integer crack-plane and crack-front "
                "Miller indices"
            )

        sample = _LATTICE_BUILDERS[lattice](
            element,
            float(lattice_constant),
            size_tuple,
            plane_indices,
            front_indices,
            shift=None if shift is None else np.asarray(shift, dtype=float),
        )

        if boundary_width is not None:
            widths = np.asarray(boundary_width, dtype=float)
            if widths.shape != (2,) or np.any(~np.isfinite(widths)) or np.any(widths < 0.0):
                raise ValueError("boundary_width must contain two non-negative values")
            clusters.set_groups(sample, size_tuple, float(widths[0]), float(widths[1]))
            if fix_boundary:
                sample.set_constraint(FixAtoms(mask=sample.arrays["groups"] == 0))
        elif fix_boundary:
            raise ValueError("fix_boundary=True requires boundary_width")

        if not np.isfinite(vacuum) or vacuum < 0.0:
            raise ValueError("vacuum must be finite and non-negative")
        if vacuum:
            sample.center(vacuum=float(vacuum), axis=(0, 1))

        tip = np.array([sample.cell[0, 0] / 2.0, sample.cell[1, 1] / 2.0])
        sample.info.update(
            {
                "crack_tip_x": float(tip[0]),
                "crack_tip_y": float(tip[1]),
                "crack_lattice": lattice,
                "crack_plane_normal": self.crack_plane_normal_crystal.copy(),
                "crack_front": self.crack_front_crystal.copy(),
            }
        )
        return sample

    def apply_k_field(
        self,
        atoms,
        k_i: float,
        *,
        k_ii: float = 0.0,
        crack_tip=None,
        inplace: bool = False,
    ):
        """Apply an anisotropic LEFM displacement field using matscipy.

        ``k_i`` and ``k_ii`` are absolute stress-intensity factors in
        MPa sqrt(m). The displacement is applied to the positions supplied in
        ``atoms``; use a pristine sample for an absolute K-controlled state,
        or apply ``delta K`` to a previously deformed sample for incremental
        loading.

        Parameters
        ----------
        atoms
            ASE ``Atoms`` object in the local crack coordinate system.
        k_i, k_ii
            Applied mode-I and mode-II stress intensities in MPa sqrt(m).
        crack_tip
            Optional ``(x, y)`` position in Angstrom. The stored sample tip or
            the x-y cell centre is used by default.
        inplace
            Modify ``atoms`` directly instead of returning a copy.
        """
        k_i = float(k_i)
        k_ii = float(k_ii)
        if not np.isfinite(k_i) or not np.isfinite(k_ii):
            raise ValueError("k_i and k_ii must be finite")
        if len(atoms) == 0:
            raise ValueError("cannot apply a K-field to an empty sample")

        loaded = atoms if inplace else atoms.copy()
        if crack_tip is None:
            tip_x = float(
                loaded.info.get("crack_tip_x", loaded.cell[0, 0] / 2.0)
            )
            tip_y = float(
                loaded.info.get("crack_tip_y", loaded.cell[1, 1] / 2.0)
            )
        else:
            tip = np.asarray(crack_tip, dtype=float)
            if tip.shape != (2,) or np.any(~np.isfinite(tip)):
                raise ValueError("crack_tip must contain two finite coordinates")
            tip_x, tip_y = tip

        distances = np.hypot(
            loaded.positions[:, 0] - tip_x,
            loaded.positions[:, 1] - tip_y,
        )
        if np.any(distances < 1e-12):
            raise ValueError(
                "an atom lies exactly at the crack-tip singularity; shift crack_tip"
            )

        k_i_matscipy = k_i * _MPA_SQRT_M_TO_GPA_SQRT_ANGSTROM
        k_ii_matscipy = k_ii * _MPA_SQRT_M_TO_GPA_SQRT_ANGSTROM
        ux, uy = self._matscipy_crack.displacements(
            loaded.positions[:, 0],
            loaded.positions[:, 1],
            tip_x,
            tip_y,
            k_i_matscipy,
            kII=k_ii_matscipy,
        )
        displacement = np.column_stack((ux, uy, np.zeros(len(loaded))))
        loaded.positions[:] += displacement
        loaded.set_array("k_field_displacement", displacement)
        loaded.info.update(
            {
                "crack_tip_x": float(tip_x),
                "crack_tip_y": float(tip_y),
                "K_I_MPa_sqrt_m": k_i,
                "K_II_MPa_sqrt_m": k_ii,
            }
        )
        return loaded

    @classmethod
    def from_cubic(
        cls,
        c11: float,
        c12: float,
        c44: float,
        crack_plane_normal,
        crack_front,
    ) -> "FractureSimulation":
        """Construct a simulation from three cubic elastic constants in GPa."""
        stiffness = np.array(
            [
                [c11, c12, c12, 0.0, 0.0, 0.0],
                [c12, c11, c12, 0.0, 0.0, 0.0],
                [c12, c12, c11, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, c44, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, c44, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, c44],
            ],
            dtype=float,
        )
        return cls(stiffness, crack_plane_normal, crack_front)

    def calculate_k1g(self, surface_energy: float) -> float:
        """Return the anisotropic Griffith ``K_1g`` in MPa sqrt(m).

        ``surface_energy`` is the energy of one fracture surface in J/m^2;
        the Griffith energy release rate is therefore ``2 * surface_energy``.
        Matscipy supplies the anisotropic crack energy factor. The final
        factor converts ``sqrt(GPa * J/m^2)`` to ``MPa sqrt(m)``.
        """
        if not np.isfinite(surface_energy) or surface_energy < 0.0:
            raise ValueError("surface_energy must be a finite, non-negative value")
        return float(
            _SIF_CONVERSION * self._matscipy_crack.k1g(float(surface_energy))
        )

    def calculate_kie(
        self,
        unstable_stacking_fault_energy: float,
        theta: float,
        phi: float,
        *,
        return_details: bool = False,
    ) -> float | RiceCriterionResult:
        """Return the anisotropic Rice emission ``K_Ie`` in MPa sqrt(m).

        Parameters
        ----------
        unstable_stacking_fault_energy
            Unstable stacking-fault energy, ``gamma_usf``, in J/m^2.
        theta
            Angle in radians from the crack plane to the slip plane.
        phi
            Angle in radians from the in-plane direction normal to the crack
            front to the slip direction.
        return_details
            Also return the Stroh elastic coefficient and resolved-shear
            orientation factor used in the criterion.
        """
        gamma_usf = float(unstable_stacking_fault_energy)
        theta = float(theta)
        phi = float(phi)
        if not np.isfinite(gamma_usf) or gamma_usf < 0.0:
            raise ValueError(
                "unstable_stacking_fault_energy must be finite and non-negative"
            )
        if not np.isfinite(theta) or not np.isfinite(phi):
            raise ValueError("theta and phi must be finite")

        elastic_coefficient = self._rice_elastic_coefficient(theta, phi)
        shear_factor = self._resolved_shear_factor(theta) * np.cos(phi)
        if shear_factor <= 0.0:
            raise ValueError(
                "the selected slip system has a non-positive resolved shear factor "
                "under positive mode-I loading"
            )

        kie = float(
            _SIF_CONVERSION
            * np.sqrt(gamma_usf * elastic_coefficient)
            / shear_factor
        )
        if return_details:
            return RiceCriterionResult(kie, elastic_coefficient, shear_factor)
        return kie

    def _rice_elastic_coefficient(self, theta: float, phi: float) -> float:
        """Compute ``s Lambda(theta)^-1 s^T`` from the Stroh eigenproblem."""
        stiffness = self.rotated_elastic_constants
        q = stiffness[np.ix_((0, 5, 4), (0, 5, 4))]
        r = stiffness[np.ix_((0, 5, 4), (5, 1, 3))]
        t = stiffness[np.ix_((5, 1, 3), (5, 1, 3))]

        t_inv = np.linalg.inv(t)
        n1 = -t_inv @ r.T
        n2 = t_inv
        n3 = r @ t_inv @ r.T - q
        stroh = np.block([[n1, n2], [n3, n1.T]])

        eigenvalues, eigenvectors = np.linalg.eig(stroh)
        selected = np.flatnonzero(eigenvalues.imag > 1e-10)
        if selected.size != 3:
            raise ValueError(
                "could not identify the three decaying Stroh eigenmodes; "
                "check the elastic constants"
            )
        a = eigenvectors[:3, selected]
        b = eigenvectors[3:, selected]
        lambda_matrix = 0.5 * np.real(1j * a @ np.linalg.inv(b))
        lambda_matrix = 0.5 * (lambda_matrix + lambda_matrix.T)

        cosine, sine = np.cos(theta), np.sin(theta)
        sigma = np.array(
            [[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]]
        )
        lambda_theta = sigma @ lambda_matrix @ sigma.T
        slip_direction = np.array([np.cos(phi), 0.0, np.sin(phi)])
        coefficient = float(
            np.real(slip_direction @ np.linalg.solve(lambda_theta, slip_direction))
        )
        if coefficient <= 0.0:
            raise ValueError("the Rice elastic coefficient is not positive")
        return coefficient

    def _resolved_shear_factor(self, theta: float) -> float:
        """Resolve the anisotropic mode-I crack-tip stress onto a slip plane."""
        compliance = np.linalg.inv(self.rotated_elastic_constants)
        reduced = compliance - np.outer(compliance[:, 2], compliance[2, :]) / compliance[2, 2]
        b11, b22 = reduced[0, 0], reduced[1, 1]
        b12, b16, b26, b66 = (
            reduced[0, 1],
            reduced[0, 5],
            reduced[1, 5],
            reduced[5, 5],
        )
        roots = np.roots([b11, -2.0 * b16, 2.0 * b12 + b66, -2.0 * b26, b22])
        roots = roots[roots.imag > 1e-10]
        if roots.size != 2:
            raise ValueError(
                "could not identify the two decaying in-plane crack modes; "
                "check the elastic constants"
            )
        roots = roots[np.argsort(roots.real)[::-1]]
        s1, s2 = roots
        cosine, sine = np.cos(theta), np.sin(theta)
        root1 = np.sqrt(cosine + s1 * sine)
        root2 = np.sqrt(cosine + s2 * sine)

        f_xx = np.real((s2 / root2 - s1 / root1) * s1 * s2 / (s1 - s2))
        f_xy = np.real((1.0 / root1 - 1.0 / root2) * s1 * s2 / (s1 - s2))
        f_yy = np.real((s1 / root2 - s2 / root1) / (s1 - s2))
        return float(
            (f_yy - f_xx) * sine * cosine
            + f_xy * (cosine * cosine - sine * sine)
        )
