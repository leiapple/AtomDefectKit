"""Load tabulated EAM potentials with matscipy, optionally thinned for speed."""

from __future__ import annotations

import os
from typing import ClassVar

import numpy as np
from matscipy.calculators.eam import EAM
from matscipy.neighbours import neighbour_list


class PerAtomEAM(EAM):
    """matscipy EAM that also returns per-atom energies (``atoms.get_potential_energies()``).

    The energy of atom ``i`` is ``F_i(rho_i) + 1/2 sum_j phi_ij(r_ij)``; the
    sum over atoms equals the total energy. Core energies of dislocation
    monopoles need it (:meth:`atomdefectkit.dislocation.DislocationMonopole.energy_profile`).
    """

    implemented_properties: ClassVar[list[str]] = [*EAM.implemented_properties, "energies"]

    def calculate(self, atoms, properties, system_changes):
        """Compute the matscipy properties and the per-atom energies."""
        super().calculate(atoms, properties, system_changes)
        self.results["energies"] = self.per_atom_energies(atoms)

    def per_atom_energies(self, atoms) -> np.ndarray:
        """Return the energy of each atom in eV."""
        numbers = atoms.numbers
        nat = len(atoms)
        i_n, j_n, r_n = neighbour_list("ijd", atoms, self._db_cutoff)
        density = np.zeros_like(r_n)
        pair = np.zeros_like(r_n)
        for index1, number1 in enumerate(self._db_atomic_numbers):
            mask1 = numbers[j_n] == number1
            if mask1.any():
                f1 = self.f[index1]
                if isinstance(f1, list):
                    for index2, number2 in enumerate(self._db_atomic_numbers):
                        mask = mask1 & (numbers[i_n] == number2)
                        if mask.any():
                            density[mask] = f1[index2](r_n[mask])
                else:
                    density[mask1] = f1(r_n[mask1])
            mask1 = numbers[i_n] == number1
            if mask1.any():
                for index2, number2 in enumerate(self._db_atomic_numbers):
                    mask = mask1 & (numbers[j_n] == number2)
                    if mask.any():
                        pair[mask] = self.rep[index1][index2](r_n[mask]) / r_n[mask]
        rho = np.bincount(i_n, weights=density, minlength=nat)
        energies = 0.5 * np.bincount(i_n, weights=pair, minlength=nat)
        for index, number in enumerate(self._db_atomic_numbers):
            mask = numbers == number
            if mask.any():
                energies[mask] += self.F[index](rho[mask])
        return energies


def load_eam(path, kind: str | None = None, stride: int = 1):
    """Return a matscipy EAM calculator (:class:`PerAtomEAM`) for a ``.fs``/``.eam.alloy`` file.

    Tabulated potentials often store 10^4-10^5 points per function, which makes
    spline evaluation the bottleneck. ``stride`` keeps every ``stride``-th point;
    for the Marinica W EAM4 (``tests/data/w_eam4.fs``), ``stride=50`` changes
    forces by less than 1e-4 eV/Angstrom and is about 30x faster.

    Args:
        path: Potential file.
        kind: ``"eam/fs"`` or ``"eam/alloy"``. Inferred from the file name
            (``.fs`` means Finnis-Sinclair) when omitted.
        stride: Keep every ``stride``-th tabulated point; 1 keeps all.

    Returns:
        PerAtomEAM: The calculator; it also gives per-atom energies.
    """
    path = os.fspath(path)
    kind = kind or ("eam/fs" if path.endswith(".fs") else "eam/alloy")
    if stride == 1:
        return PerAtomEAM(path, kind=kind)

    from matscipy.calculators.eam.calculator import _make_splines
    from matscipy.calculators.eam.io import read_eam

    _, params, embedding, density, repulsion = read_eam(path, kind=kind)
    dr = params.distance_grid_spacing * stride
    return PerAtomEAM(
        atomic_numbers=params.atomic_numbers,
        F=_make_splines(params.density_grid_spacing * stride, embedding[..., ::stride]),
        f=_make_splines(dr, density[..., ::stride]),
        rep=_make_splines(dr, repulsion[..., ::stride]),
        cutoff=params.cutoff,
    )
