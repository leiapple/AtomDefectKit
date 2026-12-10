Workflows
=========

Materials and crystal prototypes
--------------------------------

The workflows take their structure-specific inputs from
:mod:`atomdefectkit.materials` instead of hard-coding BCC geometry:

* a :class:`~atomdefectkit.materials.CrystalPrototype` describes one crystal
  structure: the conventional-cell builder, interstitial sites, point-defect
  supercell, surfaces, phonon band path, stacking-fault slip systems,
  traction-separation surfaces, screw-dislocation geometry and named
  dislocation geometries (``dislocations``) for the monopole builder;
* a :class:`~atomdefectkit.materials.Material` combines a prototype with
  chemical species and a starting lattice constant.

``BCC`` and ``B2`` prototypes ship with the package; V, Nb, Ta, Mo and W are
registered BCC materials and NiAl, CoTi and FeAl registered B2 compounds.
:func:`~atomdefectkit.materials.resolve_material` builds any other material from
a formula, a structure name and a starting lattice constant, e.g.
``resolve_material("CuZn", 2.95, structure="b2")``. :func:`atomdefectkit.benchmarks.run_benchmark` runs
every step the material's prototype defines and skips the rest:

.. code-block:: python

   from atomdefectkit import BasicProperties, Material, register_material
   from atomdefectkit.benchmarks import run_benchmark
   from atomdefectkit.materials import BCC

   register_material(Material("Cr", ("Cr",), BCC, initial_a0=2.88))
   workflow = BasicProperties(model_name="mace", working_dir="Test_Cr_mace")
   run_benchmark(workflow, "Cr", label="MACE", steps=["basic", "stacking_fault"])

``run_benchmark`` also takes a bare ASE calculator, with outputs in
``working_dir``:

.. code-block:: python

   from ase.calculators.emt import EMT

   run_benchmark(EMT(), "Cu", initial_a0=3.6, steps=["basic"], working_dir="Test_Cu_emt")

Inside a step, ``ctx.calculator`` is the calculator and ``ctx.working_dir`` the
output directory.

Benchmark steps and options
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The benchmark is a list of registered steps (:mod:`atomdefectkit.steps`):
``basic``, ``phonon``, ``stacking_fault``, ``traction_separation`` and
``screw``. Requirements run automatically (every built-in step needs
``basic``). Each step has named options with defaults, changed per run with
``step_options``; unknown steps or options raise before any calculation:

.. code-block:: python

   run_benchmark(
       workflow, "W", label="MACE",
       steps=["stacking_fault", "screw"],
       step_options={
           "stacking_fault": {"n_points": {"110": 30, "112": 40}, "fmax": 0.01},
           "screw": {"n_images": 9},
       },
       plot=False,
   )

``atomdefectkit.steps.get_step("stacking_fault").options`` lists a step's
options and defaults. Add a step with :func:`atomdefectkit.steps.register_step`:

.. code-block:: python

   from atomdefectkit import register_step

   @register_step("volume_per_atom", requires=("basic",), options={"scale": 1.0})
   def volume_per_atom(ctx):
       """Volume per atom of the equilibrium cell."""
       atoms = ctx.results["basic"]["atoms"]
       return {"value": ctx.options["scale"] * atoms.get_volume() / len(atoms)}

The step receives a :class:`~atomdefectkit.steps.BenchmarkContext` with the
workflow, material, label, options and earlier results, and returns a
dictionary. Its JSON-serializable part is saved in ``results.json``.

Outputs
^^^^^^^

``run_benchmark`` writes model results only, in files whose names and columns
match the packaged DFT data:

.. code-block:: text

   results.json                    summary of every step that ran
   basic_properties.json           volumes/energies per atom, C11/C12/C44, surface and defect energies
   phonon_bands.json
   stacking_fault_<plane>.csv      reaction_coordinate,energy_J_per_m2
   traction_separation_<hkl>.csv   separation,traction (Angstrom, GPa)
   peierls_barrier.csv             reaction_coordinate,energy_meV_per_dislocation
   core_trajectory.csv
   figures/                        model-only figures
   logs/  stacking_fault/  traction_separation/  screw_disloc/   logs and trajectories

Comparing with DFT
^^^^^^^^^^^^^^^^^^

DFT reference data live in ``atomdefectkit/data/<material id>/``. Each folder
has a ``manifest.json`` that maps data keys such as ``basic_properties``,
``stacking_fault_110`` or ``peierls_barrier`` to files and documents their
columns and units. Look files up with
:func:`atomdefectkit.data.reference_file`; adding data for a new material only
needs a new folder.

The comparison is post-processing. ``scripts/compare_with_dft.py`` reads a
finished run, writes overlay figures and a ``differences.csv`` table to
``<run>/comparison/``, and accepts your own reference folder with
``--reference-dir``:

.. code-block:: bash

   python scripts/compare_with_dft.py Test_W_mace
   python scripts/compare_with_dft.py Test_W_mace Test_W_grace --material W

Every function in :mod:`atomdefectkit.plotting` takes one dataset or a mapping
``{label: dataset}``, so the same functions overlay any datasets:

.. code-block:: python

   from atomdefectkit.data import reference_file
   from atomdefectkit.plotting import plot_stacking_fault
   from atomdefectkit.stacking_fault import StackingFaultCurve

   plot_stacking_fault(
       {
           "MACE": StackingFaultCurve.from_csv("Test_W_mace/stacking_fault_110.csv"),
           "DFT": StackingFaultCurve.from_csv(reference_file("W", "stacking_fault", "110")),
       },
       "W_110.png",
   )

BasicProperties
---------------

``BasicProperties`` holds one calculator and an output directory. It can be
initialized either from a registered model name or from an existing
ASE-compatible calculator. Its ``calculate_*`` methods wrap the functions in
:mod:`atomdefectkit.bulk`, :mod:`atomdefectkit.point_defects`,
:mod:`atomdefectkit.surfaces` and :mod:`atomdefectkit.phonons`, which can also be
called directly and return result objects (:mod:`atomdefectkit.results`).
``save_properties`` writes ``basic_properties.json`` and ``plot_summary`` plots it.

Typical sequence
----------------

A common single-element workflow is:

1. build a bulk BCC cell
2. relax or fit the equilibrium lattice constant
3. compute elastic constants
4. compute point-defect properties
5. compute surface or stacking-fault properties
6. run screw-dislocation or traction-separation workflows if needed

Example
-------

.. code-block:: python

   import numpy as np
   from ase.build import bulk
   from atomdefectkit import BasicProperties

   workflow = BasicProperties(
       model_name="mace",
       model_parameters={"model_task": "omat_pbe", "default_dtype": "float64"},
       device="cuda",
       working_dir="Test_V_mace",
   )

   atoms = bulk("V", "bcc", a=2.997, cubic=True)

   a0_relax = workflow.calculate_equilibrium_a0_relax(atoms.copy(), fmax=0.001)
   volumes, energies, a0_fit = workflow.calculate_equilibrium_a0_birch_murnaghan(
       atoms.copy(),
       scales=np.linspace(0.95, 1.05, 40),
   )

   atoms.set_cell([a0_fit] * 3, scale_atoms=True)
   cij = workflow.calculate_elastic_constants(atoms.copy(), verbose=False)
   vacancy_energy = workflow.calculate_vacancy_formation_energy(atoms.copy())

Important sub-workflows
-----------------------

Stacking fault
^^^^^^^^^^^^^^

Create from ``BasicProperties.create_stacking_fault_workflow()`` to reuse the
same calculator and working directory conventions. ``calculate()`` returns a
:class:`~atomdefectkit.stacking_fault.StackingFaultCurve` in J/m^2 (save it with
``to_csv``, plot it with :func:`atomdefectkit.plotting.plot_stacking_fault`);
``stacking_fault()`` returns the energies only.

Traction separation
^^^^^^^^^^^^^^^^^^^

Create from ``BasicProperties.create_traction_separation_workflow()``.

This workflow is intended for opening-mode slab separation calculations and
plotting traction-separation curves for surfaces such as ``(100)`` and
``(110)``. ``run_pure_separation()`` returns a
:class:`~atomdefectkit.results.TractionSeparationResult`;
``save_pure_separation()`` writes the ``separation,traction`` CSV and
``plot_pure_separation()`` the model curve. Tractions are finite differences
of the energy divided by the cross-section, in GPa, and the surface energy is
half the integral of the traction curve
(:func:`~atomdefectkit.results.midpoint_tractions`).

``run_adsorbate_separation()`` scans coverages of any adsorbate (the
workflow's ``adsorbate``, ``"H"`` by default). For each coverage it draws
random site arrangements, one per seed, and averages the tractions over the
distinct arrangements, so the reported standard deviation measures the
site-to-site scatter. It writes the tables listed in its docstring and the
figures of :func:`~atomdefectkit.plotting.plot_coverage_scan`.

Screw dislocation
^^^^^^^^^^^^^^^^^

Create from ``BasicProperties.create_screw_dislocation_workflow()``, which
accepts a :class:`~atomdefectkit.materials.Material` or an element symbol. The
Burgers vector, slip plane, core shift and Peierls-valley spacing come from the
prototype's ``screw`` geometry (``BCC_SCREW`` for the 1/2<111>{110} screw).

The screw-dislocation workflow expects a physically reasonable cubic elastic
tensor. The package now checks the cubic stability conditions before building
the dislocation object:

* ``C11 - C12 > 0``
* ``C11 + 2*C12 > 0``
* ``C44 > 0``

If these conditions fail, the workflow raises a clear error and the example
scripts skip the screw-dislocation section instead of crashing the entire run.

Dislocation monopoles
^^^^^^^^^^^^^^^^^^^^^

:class:`~atomdefectkit.dislocation.DislocationMonopole` builds one straight
dislocation of any character (edge, screw or mixed) from a
:class:`~atomdefectkit.materials.DislocationGeometry`, or from the name of one
in ``material.prototype.dislocations``. The cell is a cylinder of mobile atoms
inside a shell fixed at the anisotropic Volterra field, periodic along the
line (x glide, y slip-plane normal, z line). A dislocation with a partial
Burgers vector can start as two partials (``partial_separation``).
``energy_profile()`` returns E_atm(R) for core energies; it needs a calculator
with per-atom energies, such as LAMMPS. See :doc:`b2` for the four B2
dislocations and ``scripts/run_b2_dislocations.py``.

NEB
^^^

:class:`~atomdefectkit.neb.PeierlsBarrier` runs the
screw-dislocation Peierls barrier NEB and writes optimizer progress to log
files in the chosen working directory. ``compute_barrier()`` returns a
:class:`~atomdefectkit.results.PeierlsBarrierResult` in meV per dislocation
(``dislocation_count`` defaults to 2 for a dipole cell) and
``core_trajectory()`` returns the core trajectory as a DataFrame;
``plot_barrier()`` and ``plot_core_trajectory()`` also save CSV files and figures.

Working directories and outputs
-------------------------------

Most workflows inherit from a shared path helper so they can write logs, plots,
and JSON outputs under a consistent working directory. This matters especially
for long HPC runs, where you want output files to be grouped by model and
element.
