Conventions
===========

Units
-----

Every public function and output file uses these units. Column names carry
the unit where a file has one, for example ``energy_J_per_m2``.

=============================  ======================================
Quantity                       Unit
=============================  ======================================
Length, lattice constant       Angstrom
Energy (total, formation)      eV
Volume                         Angstrom^3 per atom in EOS output
Elastic constants, stress      GPa
Surface and fault energies     J/m^2 (figures show mJ/m^2 for B2)
Traction                       GPa
Peierls barrier                meV per dislocation
Dislocation line energy        eV/Angstrom (per unit length)
Phonon frequencies             THz
Forces, ``fmax``               eV/Angstrom
=============================  ======================================

:mod:`atomdefectkit.units` holds the named conversion factors.

"Per dislocation" means the cell energy relative to the lowest NEB image,
divided by the number of equivalent dislocations in the cell
(``dislocation_count``, 2 for a dipole). It is not per unit length: divide
by the line length of the cell if you need meV/Angstrom.

Formation energies
------------------

Point-defect formation energies use the perfect-crystal energy per atom as
the reference: ``E_f = E_defect - (N_defect / N_bulk) E_bulk``. This is exact
for a pure element. For compounds it ignores chemical potentials, so B2
vacancy and antisite numbers are not formation energies in the
thermodynamic sense.

Surface energies are ``(E_slab - N E_bulk/atom) / 2A`` with both surfaces
relaxed. Stacking-fault energies are relative to the relaxed unfaulted slab.

Dislocation axes
----------------

AtomDefectKit builds every dislocation cell with

* x along the glide direction,
* y along the slip-plane normal,
* z along the dislocation line.

La Rosa et al. (2025) use a different frame (line along X, normal along Z).
:class:`~atomdefectkit.materials.DislocationGeometry` stores the crystal
directions, so convert by matching directions, not axis letters.

Output names
------------

* ``<kind>_<label>`` for curves, with ``label`` the plane or Miller index
  without separators: ``stacking_fault_110.csv``,
  ``traction_separation_100.csv``.
* Miller indices are written as ``(1, 1, 0)`` in JSON keys and ``110`` (or
  ``1-10`` with negative indices) in file names.
* ``figures/`` holds model-only figures; ``logs/`` and per-step folders hold
  optimizer logs and trajectories.

See :doc:`outputs` for every file a benchmark run writes.
