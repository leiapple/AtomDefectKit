"""Bulk properties: equation of state, lattice constant and elastic constants."""

from __future__ import annotations

import numpy as np
from ase import units
from matscipy.elasticity import fit_elastic_constants
from scipy.optimize import least_squares

from atomdefectkit.results import ElasticResult, EOSResult
from atomdefectkit.utils.optimizers import relax

#: ``(start, stop, count)`` of the linear cell scale factors for the EOS scan.
#: A narrow +-1% window keeps the Birch-Murnaghan fit close to the minimum.
DEFAULT_EOS_SCALE_RANGE = (0.99, 1.01, 30)

#: Linear cell scale factors for the EOS scan.
DEFAULT_EOS_SCALES = np.linspace(*DEFAULT_EOS_SCALE_RANGE)


def birch_murnaghan_energy(params, volume):
    """Evaluate the third-order Birch-Murnaghan equation of state.

    Args:
        params: ``(E0, B0, B0', V0)`` in eV, eV/Angstrom^3, dimensionless and Angstrom^3.
        volume: Volume(s) in Angstrom^3.

    Returns:
        Energy (or energies) in eV.
    """
    E0, B0, Bp, V0 = params
    eta = (volume / V0) ** (1.0 / 3.0)
    return E0 + (9.0 * B0 * V0 / 16.0) * (eta**2 - 1.0) ** 2 * (6.0 + Bp * (eta**2 - 1.0) - 4.0 * eta**2)


def fit_birch_murnaghan(volumes, energies) -> np.ndarray:
    """Fit the Birch-Murnaghan EOS to energy-volume data.

    A quadratic fit provides the starting guess for a bounded least-squares fit.

    Args:
        volumes: Volumes in Angstrom^3.
        energies: Energies in eV.

    Returns:
        np.ndarray: Fitted ``(E0, B0, B0', V0)``.
    """
    volumes = np.asarray(volumes, dtype=float)
    energies = np.asarray(energies, dtype=float)
    a, b, c = np.polyfit(volumes, energies, 2)
    V0 = -b / (2 * a)
    if not np.isfinite(V0) or V0 <= 0:
        V0 = volumes[np.argmin(energies)]
    E0 = a * V0**2 + b * V0 + c
    B0 = max(abs(2 * a * V0), 1e-8)
    x0 = [E0, B0, 4.0, V0]
    lower = [-np.inf, 1e-12, 0.0, min(volumes) * 0.5]
    upper = [np.inf, np.inf, 20.0, max(volumes) * 1.5]

    def residual(params, vol, energy):
        return energy - birch_murnaghan_energy(params, vol)

    return least_squares(residual, x0, bounds=(lower, upper), args=(volumes, energies)).x


def equation_of_state(atoms, calculator, scales=None) -> EOSResult:
    """Scan the cell size and fit the Birch-Murnaghan EOS.

    Args:
        atoms: Reference cell. Its first cell-vector length is taken as the
            lattice constant, e.g. a conventional cubic cell. Not modified.
        calculator: ASE calculator.
        scales: Linear scale factors applied to the cell vectors (not to the
            volume). Defaults to :data:`DEFAULT_EOS_SCALES`.

    Returns:
        EOSResult: Scanned volumes and energies, fit parameters and the
        equilibrium lattice constant in Angstrom.
    """
    scales = DEFAULT_EOS_SCALES if scales is None else scales
    volumes = []
    energies = []
    for scale in scales:
        scaled = atoms.copy()
        scaled.set_cell(atoms.cell * scale, scale_atoms=True)
        scaled.calc = calculator
        volumes.append(scaled.get_volume())
        energy = np.asarray(scaled.get_potential_energy(), dtype=float)
        if energy.size != 1:
            raise ValueError(
                "Expected the calculator to return one total energy, "
                f"but received an array with shape {energy.shape}."
            )
        energies.append(energy.item())

    volumes = np.array(volumes)
    energies = np.array(energies)
    E0, B0, Bp, V0 = fit_birch_murnaghan(volumes, energies)
    # Scale the input lattice constant isotropically to the fitted volume.
    lattice_constant = atoms.cell.cellpar()[0] * (V0 / atoms.get_volume()) ** (1.0 / 3.0)
    return EOSResult(volumes, energies, len(atoms), E0, B0, Bp, V0, float(lattice_constant))


def check_cubic_stability(elastic_constants, structure: str = "cubic") -> None:
    """Raise if cubic elastic constants violate the Born stability criteria.

    The criteria are C11 - C12 > 0, C11 + 2 C12 > 0 and C44 > 0. A model that
    gives, e.g., a negative C44 cannot hold a dislocation, so dislocation
    workflows call this before building anything.

    Args:
        elastic_constants: 6x6 elastic constants in GPa (Voigt notation).
        structure: Structure name used in the message, e.g. ``"bcc"``.

    Raises:
        ValueError: Naming every violated criterion and the three constants.
    """
    cij = np.asarray(elastic_constants, dtype=float)
    c11, c12, c44 = float(cij[0, 0]), float(cij[0, 1]), float(cij[3, 3])
    problems = []
    if c44 <= 0.0:
        problems.append(f"C44 = {c44:.6g} GPa is not positive")
    if c11 - c12 <= 0.0:
        problems.append(f"C11 - C12 = {c11 - c12:.6g} GPa is not positive")
    if c11 + 2.0 * c12 <= 0.0:
        problems.append(f"C11 + 2 C12 = {c11 + 2.0 * c12:.6g} GPa is not positive")
    if problems:
        raise ValueError(
            f"Elastic constants are mechanically unstable for cubic {structure.upper()} "
            f"(C11={c11:.6g}, C12={c12:.6g}, C44={c44:.6g} GPa): {'; '.join(problems)}. "
            "Aborting the dislocation calculation."
        )


def relax_lattice_constant(atoms, calculator, fmax=0.01, logfile=None) -> float:
    """Relax the cell lengths with BFGS and return the first lattice parameter.

    Only the three normal strains are relaxed (StrainFilter with fixed shear),
    so the cell keeps its angles. The returned ``a`` is the lattice constant only
    for a cubic conventional cell; for other cells read ``atoms.cell`` instead.

    Args:
        atoms: Structure to relax in place.
        calculator: ASE calculator.
        fmax: Convergence threshold passed to the optimizer.
        logfile: Optional optimizer logfile path.

    Returns:
        float: Relaxed lattice parameter ``a`` in Angstrom.
    """
    relax(
        atoms,
        calculator,
        optimizer="BFGS",
        fmax=fmax,
        logfile=logfile,
        cell_filter="strain",
        mask=[True, True, True, False, False, False],
    )
    return float(atoms.cell.cellpar()[0])


def elastic_constants(atoms, calculator, symmetry="cubic", verbose=False) -> ElasticResult:
    """Fit elastic constants with matscipy.

    Args:
        atoms: Equilibrium structure. The calculator is attached to it.
        calculator: ASE calculator.
        symmetry: Crystal symmetry for the fit, e.g. ``"cubic"``.
        verbose: Passed to ``matscipy.elasticity.fit_elastic_constants``.

    Returns:
        ElasticResult: 6x6 elastic constants in GPa.
    """
    atoms.calc = calculator
    cij, _ = fit_elastic_constants(atoms, symmetry=symmetry, verbose=verbose)
    return ElasticResult(cij / units.GPa, symmetry=symmetry)
