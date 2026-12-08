"""Relaxed surface energies."""

from __future__ import annotations

import numpy as np

from atomdefectkit.results import SurfaceEnergyResult
from atomdefectkit.units import EV_PER_A2_TO_J_PER_M2
from atomdefectkit.utils.optimizers import relax_two_stage
from atomdefectkit.utils.slabs import build_surface_slab


def surface_energy(atoms, calculator, miller, vacuum=10.0, n_layers=5, logfile_prefix=None) -> float:
    """Calculate a relaxed surface energy.

    Args:
        atoms: Bulk structure used to build the slab. Not modified.
        calculator: ASE calculator.
        miller: Surface Miller indices.
        vacuum: Vacuum thickness passed to ``ase.build.surface`` in Angstrom.
        n_layers: Number of atomic layers in the slab.
        logfile_prefix: Optional optimizer logfile prefix.

    Returns:
        float: Surface energy in J/m^2.
    """
    slab = build_surface_slab(atoms, miller, layers=n_layers, repeat=(1, 1, 1), vacuum=vacuum, center_axis=None)
    slab = relax_two_stage(slab, calculator, logfile_prefix=logfile_prefix)
    bulk = relax_two_stage(atoms.copy(), calculator, logfile_prefix=logfile_prefix)
    bulk_energy = bulk.get_potential_energy() / len(bulk)

    cell = slab.get_cell()
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    energy = (slab.get_potential_energy() - bulk_energy * len(slab)) / (2 * area)
    return float(energy * EV_PER_A2_TO_J_PER_M2)


def surface_energies(atoms, calculator, surfaces, vacuum=20.0, n_layers=8, logfile_prefix=None) -> SurfaceEnergyResult:
    """Calculate relaxed surface energies for several Miller indices.

    Returns:
        SurfaceEnergyResult: Surface energies in J/m^2 keyed by Miller index.
    """
    return SurfaceEnergyResult(
        {
            tuple(int(i) for i in miller): surface_energy(
                atoms, calculator, miller, vacuum=vacuum, n_layers=n_layers, logfile_prefix=logfile_prefix
            )
            for miller in surfaces
        }
    )
