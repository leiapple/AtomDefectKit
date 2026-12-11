Benchmark outputs
=================

``run_benchmark`` (and the ``atomdefectkit`` command) writes model results
only. File names and columns match the packaged DFT data in
``atomdefectkit/data/<material>/``, so ``scripts/compare_with_dft.py`` can
overlay a run on the reference without any conversion.

Top level
---------

.. code-block:: text

   <working_dir>/
     results.json                   material, label, steps, step options, per-step summary
     basic_properties.json          basic step
     phonon_bands.json              phonon step
     stacking_fault_<plane>.csv     stacking_fault step, one per slip system
     traction_separation_<hkl>.csv  traction_separation step, one per surface
     peierls_barrier.csv            screw step
     core_trajectory.csv            screw step
     figures/                       one PNG per data file
     logs/basic/                    optimizer logs of the basic step
     stacking_fault/                trajectories and per-point logs
     traction_separation/<hkl>/     relaxation logs and trajectories
     screw_disloc/                  dipole relaxations, NEB, DD maps

Files by step
-------------

``basic``
   ``basic_properties.json``: ``volumes`` (Angstrom^3/atom) and ``energies``
   (eV/atom) of the EOS scan; ``C11``, ``C12``, ``C44`` and the 6x6 ``Cij``
   (GPa); ``surface_energies`` keyed by Miller index (J/m^2); and
   ``<defect>_formation_energy`` (eV) for the vacancy and each interstitial
   site of the prototype, e.g. ``inter_110_formation_energy``.
   Figure: ``figures/basic_properties.png``.

``phonon``
   ``phonon_bands.json``: ``formula``, ``band_path`` (high-symmetry labels),
   ``distances`` and ``frequencies_THz``.
   Figure: ``figures/phonon_dispersion.png``.

``stacking_fault``
   ``stacking_fault_<plane>.csv`` with ``reaction_coordinate`` (fraction of
   the slip vector) and ``energy_J_per_m2``.
   ``stacking_fault/stacking_fault_<material>_<plane>.xyz`` holds the
   sheared structures when ``write_xyz`` is on. The per-point optimizer logs
   ``stacking_fault_step_<i>.log`` are shared by all planes, so only the last
   plane's logs remain.

``traction_separation``
   ``traction_separation_<hkl>.csv`` with ``separation`` (Angstrom) and
   ``traction`` (GPa, midpoint differences of the energy curve).
   ``traction_separation/<hkl>/`` holds the slab relaxation logs and
   ``trajectory_pure.extxyz``.

``screw``
   ``peierls_barrier.csv``: ``reaction_coordinate``,
   ``energy_meV_per_dislocation``.
   ``core_trajectory.csv``: ``x_A``, ``y_A``, ``delta_x_A``, ``delta_y_A``.
   ``screw_disloc/`` holds the dipole relaxation logs, ``dd_plot_initial.png``
   and ``dd_plot_final.png``, ``neb.traj``, ``neb_<i>.poscar`` and
   ``core_trajectory_stress.csv`` (per-image ``sigma_*_GPa``).
   Figures: ``figures/peierls_barrier.png``, ``figures/core_trajectory.png``.
   The step is skipped, with the reason in ``results.json``, when the
   elastic constants fail the Born stability criteria (for example a
   negative C44).

Comparison
----------

``scripts/compare_with_dft.py <run> [<run> ...]`` writes overlay figures and
``differences.csv`` to ``<run>/comparison/``. Pass ``--reference-dir`` to use
your own reference folder.
