"""Point-defect formation energies.

Formation energies use the perfect-crystal energy per atom as the reference,
which is exact for a pure element. For compounds they ignore chemical
potentials.
"""

from __future__ import annotations

from atomdefectkit.materials import Material
from atomdefectkit.results import PointDefectResult
from atomdefectkit.utils.optimizers import relax_two_stage


def perfect_supercell_energy(atoms, calculator, supercell=(4, 4, 4)) -> float:
    """Return the energy in eV of the unrelaxed perfect ``atoms.repeat(supercell)``.

    Pass it as ``perfect_energy`` to the formation-energy functions to avoid
    recomputing it for every defect.
    """
    perfect = atoms.repeat(supercell)
    perfect.calc = calculator
    return float(perfect.get_potential_energy())


def vacancy_formation_energy(
    atoms, calculator, supercell=(4, 4, 4), site_index=0, logfile_prefix=None, perfect_energy=None
) -> float:
    """Calculate the relaxed mono-vacancy formation energy.

    Args:
        atoms: Equilibrium unit cell. Not modified.
        calculator: ASE calculator.
        supercell: Repetitions used to build the supercell.
        site_index: Supercell atom to remove, e.g. to choose the sublattice.
        logfile_prefix: Optional optimizer logfile prefix, see
            :func:`~atomdefectkit.utils.optimizers.relax_two_stage`.
        perfect_energy: Energy of the perfect supercell in eV, see
            :func:`perfect_supercell_energy`. Computed if not given.

    Returns:
        float: Vacancy formation energy in eV.
    """
    if perfect_energy is None:
        perfect_energy = perfect_supercell_energy(atoms, calculator, supercell)
    defect = atoms.repeat(supercell)
    n_perfect = len(defect)
    del defect[site_index]
    defect.calc = calculator
    defect_energy = relax_two_stage(defect, calculator, logfile_prefix=logfile_prefix).get_potential_energy()
    return float(defect_energy - perfect_energy * (n_perfect - 1) / n_perfect)


def interstitial_formation_energy(
    atoms,
    calculator,
    species,
    position,
    dumbbell=False,
    relax=True,
    supercell=(4, 4, 4),
    host_index=1,
    logfile_prefix=None,
    perfect_energy=None,
) -> float:
    """Calculate a self- or foreign-interstitial formation energy.

    Args:
        atoms: Equilibrium unit cell. Not modified.
        calculator: ASE calculator.
        species: Chemical symbol of the inserted atom.
        position: Cartesian position in Angstrom. With ``dumbbell=True``, a pair
            of positions: supercell atom ``host_index`` moves to the first one and
            the new atom is placed at the second.
        dumbbell: Whether to build a split (dumbbell) interstitial.
        relax: Whether to relax the defect structure.
        supercell: Repetitions used to build the supercell.
        host_index: Supercell atom split into the dumbbell.
        logfile_prefix: Optional optimizer logfile prefix.
        perfect_energy: Energy of the perfect supercell in eV, see
            :func:`perfect_supercell_energy`. Computed if not given.

    Returns:
        float: Interstitial formation energy in eV.
    """
    if perfect_energy is None:
        perfect_energy = perfect_supercell_energy(atoms, calculator, supercell)
    defect = atoms.repeat(supercell)
    n_perfect = len(defect)
    if dumbbell:
        defect.positions[host_index] = position[0]
        defect.append(species)
        defect.positions[-1] = position[1]
    else:
        defect.append(species)
        defect.positions[-1] = position

    defect.calc = calculator
    if relax:
        defect = relax_two_stage(defect, calculator, logfile_prefix=logfile_prefix)
    return float(defect.get_potential_energy() - perfect_energy * (n_perfect + 1) / n_perfect)


def point_defect_energies(
    material: Material, atoms, calculator, lattice_constant=None, logfile_prefix=None
) -> PointDefectResult:
    """Calculate the vacancy and every interstitial the material's prototype defines.

    The perfect-supercell energy is computed once and shared by all defects.

    Args:
        material: Material whose prototype lists the interstitial sites.
        atoms: Equilibrium conventional cell.
        calculator: ASE calculator.
        lattice_constant: Lattice constant that scales the site positions.
            Defaults to the first cell length of ``atoms``.
        logfile_prefix: Optional optimizer logfile prefix; each defect logs to
            ``<prefix>_<defect name>_*``.

    Returns:
        PointDefectResult: Formation energies in eV keyed by defect name.
    """
    prototype = material.prototype
    a0 = atoms.cell.cellpar()[0] if lattice_constant is None else lattice_constant
    supercell = prototype.defect_supercell
    perfect_energy = perfect_supercell_energy(atoms, calculator, supercell)

    def log(name):
        return None if logfile_prefix is None else f"{logfile_prefix}_{name}"

    energies = {
        "vacancy": vacancy_formation_energy(
            atoms, calculator, supercell=supercell, logfile_prefix=log("vacancy"), perfect_energy=perfect_energy
        )
    }
    for name, site in prototype.interstitials.items():
        energies[name] = interstitial_formation_energy(
            atoms.copy(),
            calculator,
            material.interstitial_species(site),
            site.cartesian(a0),
            dumbbell=site.dumbbell,
            host_index=site.host_index,
            supercell=supercell,
            logfile_prefix=log(name),
            perfect_energy=perfect_energy,
        )
    return PointDefectResult(energies)
