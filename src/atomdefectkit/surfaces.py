"""Relaxed surface energies."""

from __future__ import annotations

import numpy as np

from atomdefectkit.data import miller_file_label
from atomdefectkit.results import SurfaceEnergyResult
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2
from atomdefectkit.utils.optimizers import relax_two_stage
from atomdefectkit.utils.slabs import build_surface_slab

#: Default vacuum thickness (Angstrom) and number of layers for surface slabs.
DEFAULT_VACUUM = 20.0
DEFAULT_N_LAYERS = 8


def _log(prefix, name):
    return None if prefix is None else f"{prefix}_{name}"


def bulk_energy_per_atom(atoms, calculator, logfile_prefix=None) -> float:
    """Relax the atomic positions of a copy of ``atoms`` and return its energy per atom in eV.

    Pass it as ``bulk_energy_per_atom`` to :func:`surface_energy` to avoid
    recomputing it for every surface.
    """
    bulk = relax_two_stage(atoms.copy(), calculator, logfile_prefix=logfile_prefix)
    return float(bulk.get_potential_energy() / len(bulk))


def surface_energy(
    atoms,
    calculator,
    miller,
    vacuum=DEFAULT_VACUUM,
    n_layers=DEFAULT_N_LAYERS,
    logfile_prefix=None,
    bulk_energy=None,
) -> float:
    """Calculate a relaxed surface energy.

    Args:
        atoms: Bulk structure used to build the slab. Not modified.
        calculator: ASE calculator.
        miller: Surface Miller indices.
        vacuum: Vacuum thickness passed to ``ase.build.surface`` in Angstrom.
        n_layers: Number of atomic layers in the slab.
        logfile_prefix: Optional optimizer logfile prefix; the slab logs to
            ``<prefix>_<hkl>_*`` and the bulk reference to ``<prefix>_bulk_*``.
        bulk_energy: Relaxed bulk energy per atom in eV, see
            :func:`bulk_energy_per_atom`. Computed if not given.

    Returns:
        float: Surface energy in J/m^2.
    """
    if bulk_energy is None:
        bulk_energy = bulk_energy_per_atom(atoms, calculator, _log(logfile_prefix, "bulk"))
    slab = build_surface_slab(atoms, miller, layers=n_layers, repeat=(1, 1, 1), vacuum=vacuum, center_axis=None)
    slab = relax_two_stage(slab, calculator, logfile_prefix=_log(logfile_prefix, miller_file_label(miller)))
    cell = slab.get_cell()
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    energy = (slab.get_potential_energy() - bulk_energy * len(slab)) / (2 * area)
    return float(energy * EV_PER_A2_TO_J_PER_M2)


def surface_energies(
    atoms, calculator, surfaces, vacuum=DEFAULT_VACUUM, n_layers=DEFAULT_N_LAYERS, logfile_prefix=None
) -> SurfaceEnergyResult:
    """Calculate relaxed surface energies for several Miller indices.

    The bulk reference is relaxed once and shared by all surfaces. The other
    arguments are as for :func:`surface_energy`.

    Returns:
        SurfaceEnergyResult: Surface energies in J/m^2 keyed by Miller index.
    """
    bulk_energy = bulk_energy_per_atom(atoms, calculator, _log(logfile_prefix, "bulk"))
    return SurfaceEnergyResult(
        {
            tuple(int(i) for i in miller): surface_energy(
                atoms,
                calculator,
                miller,
                vacuum=vacuum,
                n_layers=n_layers,
                logfile_prefix=logfile_prefix,
                bulk_energy=bulk_energy,
            )
            for miller in surfaces
        }
    )
